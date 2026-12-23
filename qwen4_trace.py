"""Capture the real per-step expert routing of a Qwen4 NPU decode (phase E).

Hooks ExpertPool's Cuts.cut: after the native cut rewrote the control packets to the slots,
reads the slot addresses of the layer's packets and maps them to expert ids through pool.expert.
The CLI runs in-process; the trace (pool id, cut index, layer, distinct expert ids) is saved
to qwen4_trace.npz.
"""
import sys
import numpy as np

import artlite.moe.pool as P

TRACE = []
ROUTES = []  # (pool id, layer, counts)
SERVED = []  # (pool id, layer, n, m, missed experts)
INIT = {}  # (pool id -> {layer: [resident experts]}) at the first Cuts.begin (after prefill)
ORIG_CUT = P.Cuts.cut
ORIG_ROUTE = P.ExpertPool.route
ORIG_SERVED = P.ExpertPool.served
ORIG_BEGIN = P.Cuts.begin


def _ids(self, k):
    L = self.layers[k]
    pool = self.pool
    base, stride = self.base[L], pool.stride(L)
    words = self.words
    ids = set()
    for at in self.len_w[L]:
        at = int(at)
        if not int(words[at]):
            continue
        lo, hi = int(words[at + 1]), int(words[at + 2])
        addr = (lo | ((hi & 0xFFFF) << 32)) & 0xFFFFFFFFFFFFFFFF
        kk = (addr - base) // stride
        slot = kk // 2
        if 0 <= slot < pool.C:
            e = int(pool.expert[L][slot])
            if e >= 0:
                ids.add(e)
    return L, sorted(ids)


def cut(self, k):
    ORIG_CUT(self, k)
    L, ids = _ids(self, k)
    TRACE.append((id(self.pool), k, L, ids))


P.Cuts.cut = cut


def served(self, L, n, m):
    SERVED.append((id(self), L, n, m, [int(e) for e, _ in self.missed[:m]]))
    return ORIG_SERVED(self, L, n, m)


P.ExpertPool.served = served


def begin(self):
    ORIG_BEGIN(self)
    pool = self.pool
    if id(pool) not in INIT:
        INIT[id(pool)] = {L: ([int(e) for e in pool.expert[L]], [int(x) for x in pool.last[L]])
                          for L in pool.layers}


P.Cuts.begin = begin


def route(self, L, counts):
    res = ORIG_ROUTE(self, L, counts)
    ROUTES.append((id(self), L, np.array(counts, np.int64).copy()))
    return res


P.ExpertPool.route = route


def main():
    out = "qwen4_trace.npz"
    n = "48"
    prompt = "Count from 1 to 50, separated by commas."
    args = sys.argv[1:]
    for i, a in enumerate(args):
        if a == "--n":
            n = args[i + 1]
        elif a == "--out":
            out = args[i + 1]
        elif a == "--prompt":
            prompt = args[i + 1]
    model = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
    sys.argv = ["artlite-cli", "-m", model, "-p", prompt,
                "-n", n, "-c", "4096", "--greedy", "--moe-slots", "32"]
    from models.cli import main as cli_main
    try:
        cli_main()
    except SystemExit:
        pass
    # group by Cuts instance (main pool has 40 layers per step; the MTP pool fewer)
    by_pool = {}
    for pid, k, L, ids in TRACE:
        by_pool.setdefault(pid, []).append((k, L, ids))
    saved = {}
    for j, (pid, seq) in enumerate(by_pool.items()):
        layers = sorted({L for _, L, _ in seq})
        n = len(layers)
        steps = []
        for i in range(0, len(seq), n):
            chunk = seq[i:i + n]
            if any(L != chunk[0][1] + t for t, (_, L, _) in enumerate(chunk)):
                print(f"pool {j}: non-uniform layer order at cut {i}", flush=True)
            steps.append({L: ids for _, L, ids in chunk})
        saved[f"layers_{j}"] = np.array(layers, np.int32)
        for s_i, st in enumerate(steps):
            for L, ids in st.items():
                saved[f"p{j}_s{s_i}_L{L}"] = np.array(ids, np.int32)
        print(f"pool {j}: {len(layers)} layers, {len(steps)} steps, "
              f"{sum(len(v) for _, _, v in seq)} expert uses", flush=True)
        if pid in INIT:
            for L, (es, ls) in INIT[pid].items():
                saved[f"init_{j}_L{L}"] = np.array(es, np.int32)
                saved[f"init_last_{j}_L{L}"] = np.array(ls, np.int64)
            print(f"pool {j}: saved initial resident state of {len(INIT[pid])} layers", flush=True)
        sv = [x for x in SERVED if x[0] == pid]
        if sv:
            saved[f"served_n_{j}"] = np.array([x[2] for x in sv], np.int32)
            saved[f"served_m_{j}"] = np.array([x[3] for x in sv], np.int32)
            saved[f"served_L_{j}"] = np.array([x[1] for x in sv], np.int32)
            print(f"pool {j}: served records {len(sv)}, misses {sum(x[3] for x in sv)}", flush=True)
    # prefill route counts (the prompt's last chunk per layer, summed)
    pools = sorted({pid for pid, _, _ in ROUTES})
    for j, pid in enumerate(pools):
        rows = [c for p, _, c in ROUTES if p == pid]
        if rows:
            saved[f"route_{j}"] = np.stack(rows)
            ls = sorted({L for p, L, _ in ROUTES if p == pid})
            saved[f"route_layers_{j}"] = np.array(ls, np.int32)
            print(f"route pool {j}: {len(rows)} routes of {rows[0].size} experts", flush=True)
    np.savez_compressed(out, **saved)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
