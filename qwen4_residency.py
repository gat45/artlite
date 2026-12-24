"""Phase E: residency policies and next-step prediction on a real Qwen4 decode trace.

Trace: qwen4_trace.npz (pool 1 = the 40 main layers, C=32 slots; qwen4_trace.py).
Policies per layer over the per-step distinct expert sets:
- LRU: Artlite's ExpertPool (verify it reproduces the measured 74.8% / 2879 misses);
- LFU: frequency over the history, recency tie-break;
- LFRU-decay: exponentially decaying frequency (alpha 0.9 per step) + LRU tie-break;
- Oracle: Belady's optimal offline eviction (upper bound for the same capacity).
Prediction: npu-rtx's ``tensor_hint`` (linear / geometric / persistence) and an EMA frequency
predictor; recall of the next step's set and coverage of the next step's LRU misses.
Also drives npu-rtx's ``ExpertResidencyManager`` on one layer to check its budget/lease API
with the trace (promote/get/evict/lease).
"""
import importlib.util
import os

import numpy as np

NPURTX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "npu-rtx-src", "runtime")
_spec = importlib.util.spec_from_file_location("npu_rtx_ug", os.path.join(NPURTX, "unified_graph.py"))
ug = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ug)
_spec = importlib.util.spec_from_file_location("npu_rtx_rm", os.path.join(NPURTX, "residency_manager.py"))
rm_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rm_mod)
ExpertResidencyManager = rm_mod.ExpertResidencyManager

EXPERT_BYTES = 1_781_760  # (Qwen4 UD-IQ4_XS: 2 halves x col_stride 890,880)


def load_trace(path="qwen4_trace.npz"):
    z = np.load(path)
    layers = [int(x) for x in z["layers_1"]]
    n_steps = 0
    while f"p1_s{n_steps}_L{layers[0]}" in z:
        n_steps += 1
    steps = []
    for s in range(n_steps):
        steps.append({L: [int(e) for e in z[f"p1_s{s}_L{L}"]] for L in layers})
    init = {}
    for L in layers:
        key = f"init_1_L{L}"
        if key in z:
            init[L] = ([int(e) for e in z[key]], [int(x) for x in z[f"init_last_1_L{L}"]])
    return layers, steps, init


def load_actual(path="qwen4_trace.npz"):
    """Actual served records of pool 1: per step, {layer: missed experts}."""
    z = np.load(path)
    if "served_L_1" not in z:
        return None
    Ls, ns, ms = z["served_L_1"], z["served_n_1"], z["served_m_1"]
    n_layers = len(z["layers_1"])
    out = []
    for s in range(len(Ls) // n_layers):
        seg = slice(s * n_layers, (s + 1) * n_layers)
        out.append({int(L): (int(n), int(m)) for L, n, m in zip(Ls[seg], ns[seg], ms[seg])})
    return out


def simulate(steps, layers, C, policy, init=None, want_misses=False):
    """Return (uses, misses[, miss_sets]) for one policy over the trace (slot-exact LRU as C++ pool_serve)."""
    uses = misses = 0
    miss_sets = {}
    for L in layers:
        es0, la0 = (init or {}).get(L, ([], []))
        exps = list(es0)[:C] + [-1] * (C - len(es0))
        last = list(la0)[:C] + [0] * (C - len(la0))
        slot_of = {e: i for i, e in enumerate(exps) if e >= 0}
        freq = {}
        clock = max(last, default=0)  # (the pool's clock continues after the prefill's settle)
        seq = [set(steps[s][L]) for s in range(len(steps))]

        def next_use(e, s):
            if e < 0:
                return 10 ** 9
            for t in range(s + 1, len(seq)):
                if e in seq[t]:
                    return t
            return 10 ** 9

        for s, S in enumerate(seq):
            clock += 1
            ids = sorted(S)
            uses += len(ids)
            miss = [e for e in ids if e not in slot_of]
            misses += len(miss)
            if want_misses:
                miss_sets[(L, s)] = set(miss)
            for e in ids:  # (hits advance first, as pool_serve)
                if e in slot_of:
                    last[slot_of[e]] = clock
            if miss:
                if policy == "lru":
                    order = sorted(range(C), key=lambda i: (last[i], i))
                elif policy == "lfu":
                    order = sorted(range(C), key=lambda i: (exps[i] in S,
                                                            freq.get(exps[i], 0.0) if exps[i] >= 0 else -1.0,
                                                            last[i], i))
                elif policy == "decay":
                    order = sorted(range(C), key=lambda i: (exps[i] in S,
                                                            freq.get(exps[i], 0.0) if exps[i] >= 0 else -1.0,
                                                            last[i], i))
                elif policy == "oracle":
                    order = sorted(range(C), key=lambda i: (exps[i] in S, -next_use(exps[i], s), last[i], i))
                for j, e in enumerate(miss):
                    f = order[j]
                    old = exps[f]
                    if old >= 0:
                        slot_of.pop(old, None)
                    exps[f] = e
                    slot_of[e] = f
            for e in ids:
                last[slot_of[e]] = clock
            for e in S:
                freq[e] = freq.get(e, 0.0) + 1.0
            if policy == "decay":
                for e in list(freq):
                    if e not in S:
                        freq[e] *= 0.9
    return (uses, misses, miss_sets) if want_misses else (uses, misses)


def predict_eval(steps, layers, miss_sets, k_values=(8, 16, 32)):
    """Next-step set prediction recall and coverage of the next step's LRU misses."""
    res = {k: {m: [0, 0] for m in ("persistence", "linear", "geometric", "ema")} for k in k_values}
    miss_cov = {k: [0, 0] for k in k_values}
    for L in layers:
        seq = [np.zeros(256, np.float32) for _ in range(len(steps))]
        for s in range(len(steps)):
            for e in steps[s][L]:
                seq[s][e] = 1.0
        ema = np.zeros(256, np.float32)
        for s in range(len(steps) - 1):
            current, previous = seq[s], (seq[s - 1] if s > 0 else None)
            nxt = set(steps[s + 1][L])
            # Advance once per layer-step, independent of the order/number of budgets.
            ema = 0.7 * ema + 0.3 * current
            ranking = np.argsort(-ema, kind="stable")
            for k in k_values:
                preds = {
                    "persistence": tuple(np.argsort(-current, kind="stable")[:k]),
                }
                for mode in ("linear", "geometric"):
                    try:
                        preds[mode] = ug.tensor_hint(current, previous, lambda t: t, k, alpha=0.5, mode=mode)
                    except Exception:
                        preds[mode] = tuple(np.argsort(-current, kind="stable")[:k])
                preds["ema"] = tuple(ranking[:k])
                for m, p in preds.items():
                    res[k][m][0] += len(set(p) & nxt)
                    res[k][m][1] += len(nxt)
                # coverage of the next step's LRU misses
                lru_miss = miss_sets.get((L, s + 1), set())
                miss_cov[k][0] += len(set(preds["ema"]) & lru_miss)
                miss_cov[k][1] += len(lru_miss)
    return res, miss_cov


def test_manager(layers, steps):
    """Drive npu-rtx's ExpertResidencyManager on layer 0's trace with a 64 MiB VRAM budget."""
    C = 32
    budget_gib = C * EXPERT_BYTES / (1 << 30)
    rm = ExpertResidencyManager(max_vram_gib=budget_gib)
    L = layers[0]
    hits = uses = 0
    evictions = 0
    for s in range(len(steps)):
        S = steps[s][L]
        uses += len(S)
        hit = 0
        for e in S:
            if rm.get(L, e, "ffn") is not None:
                hit += 1
        hits += hit
        for e in S:
            if rm.get(L, e, "ffn") is None:
                # evict the least recently used unpinned slot until promote succeeds
                while not rm.promote(L, e, "ffn", "VRAM", EXPERT_BYTES, "IQ4_XS"):
                    cand = [(v["last_use"], k) for k, v in rm._slots.items() if not v["pinned"] and not v["readers"]]
                    if not cand:
                        break
                    old = min(cand)[1]
                    if rm.evict(old):
                        evictions += 1
                    else:
                        break
        # lease test for one served expert
        slot = rm.get(L, S[0], "ffn")
        if slot is not None:
            with rm.lease(rm._key(L, S[0], "ffn"), slot["generation"]):
                pass
    return hits, uses, evictions, rm.stats()


def main():
    layers, steps, init = load_trace()
    actual = load_actual()
    print(f"trace: {len(layers)} layers, {len(steps)} steps, "
          f"{sum(len(steps[s][L]) for s in range(len(steps)) for L in layers)} uses")
    if actual is not None:
        an = sum(n for s in actual for n, _ in s.values())
        am = sum(m for s in actual for _, m in s.values())
        print(f"actual served: {an} uses, {am} misses -> {1 - am / an:.1%} resident")
        _, _, ms_sim = simulate(steps, layers, 32, "lru", init=init, want_misses=True)
        diff = 0
        for s in range(len(steps)):
            for L in layers:
                n, m = actual[s][L]
                sim_m = len(ms_sim[(L, s)])
                if m != sim_m:
                    diff += 1
        print(f"LRU simulation vs actual: {diff} layer-steps differ (of {len(steps) * len(layers)})")
    for C in (32, 64, 128):
        row = []
        for pol in ("lru", "lfu", "decay", "oracle"):
            u, m = simulate(steps, layers, C, pol, init=init)
            row.append(f"{pol}: {1 - m / u:.1%} ({m} misses, {m * EXPERT_BYTES / 2**30:.2f} GiB read)")
        print(f"C={C:3d}  " + " | ".join(row))
    _, _, miss_sets = simulate(steps, layers, 32, "lru", init=init, want_misses=True)
    res, cov = predict_eval(steps, layers, miss_sets)
    for k in sorted(res):
        print(f"predict top-{k}:")
        for m, (h, n) in res[k].items():
            print(f"  {m:12s} recall {h / max(n, 1):.3f} ({h}/{n})")
        c = cov[k]
        print(f"  ema coverage of next-step LRU misses: {c[0] / max(c[1], 1):.3f} ({c[0]}/{c[1]})")
    h, u, ev, st = test_manager(layers, steps)
    print(f"ExpertResidencyManager layer {layers[0]} C=32: hit {h / max(u, 1):.1%} ({h}/{u}), evictions {ev}, {st}")


if __name__ == "__main__":
    main()
