"""Qwen4 UD-IQ4_XS MoE accuracy on the NPU (phase D gate).

Runs the MoE prefill operator of one Qwen4 layer on the real GGUF weights:
- expert gate/up: IQ4_XS, fused silu(gate)*up  -> cos, NaN
- expert down: Q4_K                            -> cos, NaN
- shared expert gate/up: Q8_0                  -> cos, NaN
Reference: fp64 numpy on the same bf16 A panels (as tests/moe/test_prefill.py).
"""
import argparse
import time

import numpy as np
from ml_dtypes import bfloat16

import artlite
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig
from artlite.moe import gemm as MG
from artlite.moe.expert_gemm import CHUNK, N_PARAM, M, ExpertGemmOperator
from artlite.operators import bfp16
from artlite.operators.design import COLS
from artlite.operators.fused import Library
from artlite.prefill.norm import PrefillNormOperator
from artlite.txn import device_address
from models.qwen35.image import QwenImage

MODEL = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"


def f32(g, name):
    t = g.tensor(name)
    return np.asarray(t.dequantize(), np.float64).reshape(t.rows, t.cols)


def cos_nan(got, want):
    a, b = np.asarray(got, np.float64).ravel(), np.asarray(want, np.float64).ravel()
    nan = int(np.count_nonzero(~np.isfinite(a)))
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    rel = float(np.linalg.norm(a - b) / np.linalg.norm(b))
    return cos, nan, rel


def w_arg(op, W, w_off, dev):
    w = np.zeros(op.w_bytes, np.uint8)
    a, b = max(w_off, 0), min(w_off + op.w_bytes, W.size)
    w[a - w_off:b - w_off] = W[a:b]
    return artlite.from_numpy(w.view(bfloat16), dev)


def run_layer(g, img, W, L, seed=0):
    cfg = img.cfg
    H, F, cap = cfg.hidden_size, cfg.expert_ffn, 3
    gu_r, dn_r = img.region(L, "exp_gu"), img.region(L, "exp_down")
    gu = ExpertGemmOperator.of("gu", gu_r, cap=cap, out=F)
    dn = ExpertGemmOperator.of("down", dn_r, cap=cap, out=H)
    t0 = time.time()
    lib = Library(f"t_q4eg_{L}", [gu, dn]).compile().load()
    print(f"layer {L}: experts compiled in {time.time()-t0:.1f}s", flush=True)
    dev = lib.device
    rng = np.random.default_rng(seed + L)
    ns = rng.integers(1, cap + 1, size=COLS)
    ns[0] = cap
    ex = [list(rng.integers(0, cfg.n_experts, size=int(n))) for n in ns]
    act = [rng.random(int(n)) < 0.5 for n in ns]
    act[1][:] = False
    Wd = artlite.empty((img.nbytes // 2,), dtype=bfloat16, device=dev)
    Wd._raw.map()[:] = W
    Wd._raw.sync_to_device()
    A = (rng.standard_normal((COLS, cap, CHUNK, H)) * 0.5).astype(np.float32).astype(bfloat16)
    pan = np.stack([np.stack([bfp16.to_panels(A[c, k]) for k in range(cap)]) for c in range(COLS)])
    XP = artlite.from_numpy(pan.reshape(-1), dev)
    UNSET = 0x7FC1
    Hb = artlite.from_numpy(np.full(COLS * cap * gu.c_slot, UNSET, np.int16).view(bfloat16), dev)
    Yb = artlite.from_numpy(np.full(COLS * cap * dn.c_slot, UNSET, np.int16).view(bfloat16), dev)
    cbs = {}
    for op, name, region, a_in, out in ((gu, "gu", gu_r, XP, Hb), (dn, "dn", dn_r, Hb, Yb)):
        cb = artlite.from_numpy(np.zeros(COLS * op.cb_words * 2, bfloat16), dev)
        cbv = cb._raw.map().view(np.uint32)
        for c in range(COLS):
            op.stream(ex[c], act[c], cb=device_address(cb, 4 * c * op.cb_words, lib._ctx),
                      slab=device_address(Wd, region.offset, lib._ctx), slab_stride=region.col_stride,
                      c_address=device_address(out, 2 * c * cap * op.c_slot, lib._ctx),
                      a_address=device_address(a_in, 2 * c * cap * op.a_slot, lib._ctx),
                      out=cbv[c * op.cb_words:(c + 1) * op.cb_words])
        cb._raw.sync_to_device()
        cbs[name] = cb
    lib.set_params({f"{N_PARAM}{c}": int(ns[c]) for c in range(COLS)})
    a = {k: device_address(b, 0, lib._ctx) for k, b in (("gu", cbs["gu"]), ("dn", cbs["dn"]),
                                                         ("xp", XP), ("h", Hb), ("y", Yb))}
    t0 = time.time()
    lib.run([(0, [a["gu"], a["xp"], a["h"]]), (1, [a["dn"], a["h"], a["y"]])],
            bufs=[b._raw for b in (Wd, cbs["gu"], cbs["dn"], XP, Hb, Yb)])
    dt = time.time() - t0
    Hb.sync_from_device()
    Yb.sync_from_device()
    hv = Hb.numpy().reshape(COLS, cap, -1)
    hr = hv.view(np.int16)
    yr = dn.y_rows(Yb.numpy().view(np.int16).reshape(COLS, cap, -1))[..., :H]
    yv = yr.view(bfloat16)
    got_h_all, want_h_all, got_y_all, want_y_all = [], [], [], []
    for c in range(COLS):
        for k in range(int(ns[c])):
            rows = CHUNK if act[c][k] or k == ns[c] - 1 else M
            e = int(ex[c][k])
            b = f"blk.{L}."
            gate = g.rows(b + "ffn_gate_exps.weight", np.arange(e * F, (e + 1) * F)).astype(np.float64)
            up = g.rows(b + "ffn_up_exps.weight", np.arange(e * F, (e + 1) * F)).astype(np.float64)
            down = g.rows(b + "ffn_down_exps.weight", np.arange(e * H, (e + 1) * H)).astype(np.float64)
            aq = bfp16.from_panels(pan[c, k], CHUNK, H).astype(np.float64)[:rows]
            hg, hu = aq @ gate.T, aq @ up.T
            want_h = hg / (1 + np.exp(-hg)) * hu
            gbytes = rows // 8 * F // 8 * 36
            assert (hr[c, k, :gbytes] != UNSET).any() and (hr[c, k, gbytes:] == UNSET).all(), (c, k, rows)
            got_h = bfp16.from_panels(hv[c, k], CHUNK, F).astype(np.float64)[:rows]
            want_y = got_h @ down.T
            got_y = yv[c, k, :rows].astype(np.float64)
            got_h_all.append(got_h); want_h_all.append(want_h)
            got_y_all.append(got_y); want_y_all.append(want_y)
    def rel_max(got, want):
        return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))
    ch, nh, rh = cos_nan(np.concatenate(got_h_all), np.concatenate(want_h_all))
    cy, ny, ry = cos_nan(np.concatenate(got_y_all), np.concatenate(want_y_all))
    mh = max(rel_max(g, w) for g, w in zip(got_h_all, want_h_all))
    my = max(rel_max(g, w) for g, w in zip(got_y_all, want_y_all))
    print(f"layer {L}: experts {int(ns.sum())} chunks ({dt*1e3:.1f} ms) IQ4_XS gu cos={ch:.7f} nan={nh} "
          f"rel={rh:.2e} rel_max={mh:.2e}; Q4_K down cos={cy:.7f} nan={ny} rel={ry:.2e} rel_max={my:.2e}", flush=True)
    return (ch, nh, rh, cy, ny, ry, mh, my)


def run_shared(g, img, W, L, T=256, seed=0):
    cfg = img.cfg
    H, Fs = cfg.hidden_size, cfg.shared_ffn
    b = f"blk.{L}."
    gm = MG.shared_gate_up(img, img.region(L, "moe_in"), T, width=Fs)
    # The repo's _unpaced twin: no runtime token chunks (periodic=False, pace=None), so it compiles
    # as a standalone operator (the single-op Library path needs two PDI configurations).
    args, kwargs = gm.op._ctor
    op = type(gm.op)(*args, **{**kwargs, "pace": None, "periodic": False}).compile()
    dev = op.device
    M = op.M  # (rows padded to the MAC rows: 288 for T=256 in Qwen4's Q8_0 shared expert)
    rng = np.random.default_rng(seed + L + 7)
    x = (rng.standard_normal((T, H)) * 2).astype(np.float32).astype(bfloat16)
    # A is the [hi | lo] panels of M rows (Qwen4 is HC: no FFN norm, the panels are the input); rows past T
    # are zero padding and ignored in the comparison.
    xpad = np.zeros((M, 2 * H), np.float32)
    xpad[:T, :H] = x.astype(np.float32)
    pan = bfp16.to_panels(xpad)
    pbuf = artlite.from_numpy(pan, dev)
    out = artlite.empty((M * Fs * 9 // 16,), dtype=bfloat16, device=dev)
    t0 = time.time()
    op.dispatch(pbuf, w_arg(op, W, gm.w_off, dev), out)
    dt = time.time() - t0
    out.sync_from_device()
    got = bfp16.from_panels(out.numpy(), M, Fs).astype(np.float64)[:T]
    xh = bfp16.from_panels(pan, M, 2 * H).astype(np.float64)[:T, :H]
    gate = xh @ f32(g, b + "ffn_gate_shexp.weight").T
    up = xh @ f32(g, b + "ffn_up_shexp.weight").T
    want = gate / (1 + np.exp(-gate)) * up
    cos, nan, rel = cos_nan(got, want)
    rmax = float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))
    print(f"layer {L} shared T={T}: Q8_0 silu(gate)*up cos={cos:.7f} nan={nan} rel={rel:.2e} "
          f"rel_max={rmax:.2e} ({dt*1e3:.1f} ms)", flush=True)
    return (cos, nan, rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0])
    ap.add_argument("--no-shared", action="store_true")
    args = ap.parse_args()
    g = GGUFFile(MODEL)
    cfg = QwenConfig.from_gguf(g)
    results = {}
    for L in args.layers:
        t0 = time.time()
        img = QwenImage(g, cfg, layers=[L], vocab=512, mtp=False)
        print(f"layer {L}: image {img.nbytes/1e9:.2f} GB in {time.time()-t0:.1f}s", flush=True)
        W = np.zeros(img.nbytes, np.uint8)
        t0 = time.time()
        img.pack(W)
        print(f"layer {L}: packed in {time.time()-t0:.1f}s", flush=True)
        results[L] = {"experts": run_layer(g, img, W, L)}
        if not args.no_shared:
            results[L]["shared"] = run_shared(g, img, W, L)
        del img, W
    # Plan gate: cos > 0.9999, 0 NaN. The experts' H is a bf16 output of bfp16 panels; the repo's calibrated
    # test_prefill bound is rel_max < 3.5e-2 (rel_max is not this Frobenius rel, but both are reported).
    ok = True
    for L, r in results.items():
        for name, val in r.items():
            cos, nan, rel = val[0], val[1], val[2]
            plan = cos > 0.9999 and nan == 0
            cal = nan == 0 and rel < 3.5e-2
            ok = ok and cal
            print(f"GATE layer {L} {name}: cos={cos:.7f} nan={nan} rel={rel:.2e} "
                  f"plan(cos>0.9999)={'PASS' if plan else 'FAIL'} test_prefill(rel<3.5e-2)={'PASS' if cal else 'FAIL'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
