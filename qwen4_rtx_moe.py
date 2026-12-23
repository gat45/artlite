"""Qwen4 UD-IQ4_XS MoE layers on the RTX 5070 (npu-rtx UnifiedGraph + RTXDriver, cuBLAS via ctypes).

Checks on real weights of the Qwen4 GGUF (layers 0 and 39 by default):
1. Exactness: RTXDriver vs Host engine for 4 experts (F32 weights dequantized from IQ4_XS/Q4_K).
2. Per layer: the experts used by the real decode trace (qwen4_trace.npz, 16 steps) are
   dequantized to F32, uploaded once to VRAM, bound in UnifiedGraph and run step by step;
   per-step latency, routed bytes and accuracy vs NumPy on step 0.
No torch, no CuPy: nvcuda.dll + cublas64_13.dll already present.
"""
import argparse
import sys
import time

import numpy as np

sys.path.insert(0, "C:/Users/videl/Desktop/artlite-fork/npu-rtx-src")
from runtime.moe_engines import Host, RTXDriver  # noqa: E402
from runtime.residency_manager import ExpertResidencyManager  # noqa: E402
from runtime.unified_graph import UnifiedGraph  # noqa: E402

from artlite.gguf_model import GGUFFile  # noqa: E402

MODEL = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
H, F = 2048, 512


def load_expert(g, layer, e):
    b = f"blk.{layer}."
    gate = np.ascontiguousarray(g.rows(b + "ffn_gate_exps.weight", np.arange(e * F, (e + 1) * F)),
                                dtype=np.float32).reshape(F, H)
    up = np.ascontiguousarray(g.rows(b + "ffn_up_exps.weight", np.arange(e * F, (e + 1) * F)),
                              dtype=np.float32).reshape(F, H)
    down = np.ascontiguousarray(g.rows(b + "ffn_down_exps.weight", np.arange(e * H, (e + 1) * H)),
                                dtype=np.float32).reshape(H, F)
    return gate, up, down


def rel_max(got, want):
    return float(np.abs(got - want).max() / max(np.abs(want).max(), 1e-30))


def check_experts(g, eng, layer):
    rng = np.random.default_rng(0)
    ids = [0, 1, 2, 3]
    host_blocks, dev_blocks = [], []
    t0 = time.perf_counter()
    for e in ids:
        host_blocks.append(load_expert(g, layer, e))
        dev_blocks.append(eng.upload(host_blocks[-1]))
    print(f"L{layer}: 4 experts dequant+upload: {(time.perf_counter() - t0) * 1e3:.1f} ms", flush=True)
    x = rng.standard_normal(H).astype(np.float32)
    yh = Host().run(x, list(zip(ids, host_blocks)))
    yd = eng.run(x, list(zip(ids, dev_blocks)))
    r = max(rel_max(yd[e], yh[e]) for e in ids)
    print(f"L{layer}: experts 0..3 vs Host rel_max {r:.3e}", flush=True)
    return r


def run_layer(g, eng, trace, layer):
    steps = [trace[f"p1_s{s}_L{layer}"].astype(np.int32) for s in range(16)]
    used = sorted({int(i) for s in steps for i in s})
    t0 = time.perf_counter()
    blocks = {e: eng.upload(load_expert(g, layer, e)) for e in used}
    up_s = time.perf_counter() - t0
    free, _ = eng.mem_info()
    nbytes = blocks[used[0]].nbytes
    print(f"L{layer}: trace {len(steps)} steps, {len(used)} experts used; F32 upload "
          f"{len(used) * nbytes / 1e9:.2f} GB in {up_s:.1f}s; VRAM free {free / 2**30:.2f} GiB",
          flush=True)

    mgr = ExpertResidencyManager(max_vram_gib=len(used) * nbytes / 2**30 + 0.05)
    with UnifiedGraph(mgr, {"rtx": eng}, mode="persistence") as graph:
        for e in used:
            graph.bind(layer, e, "rtx", blocks[e], nbytes, "F32")
        rng = np.random.default_rng(1 + layer)
        xs = [rng.standard_normal(H).astype(np.float32) * 0.1 for _ in steps]
        times = []
        for s, ids_s in enumerate(steps):
            ids_s = [int(i) for i in ids_s]
            weights = [1.0 / len(ids_s)] * len(ids_s)
            router = lambda _, ids_s=ids_s, weights=weights: list(zip(ids_s, weights))
            graph.start_token()
            t0 = time.perf_counter()
            graph.step(layer, xs[s], router)
            times.append((time.perf_counter() - t0) * 1e3)
        avg = sum(times) / len(times)
        nb = np.mean([len(s) for s in steps]) * nbytes
        print(f"L{layer}: 16 steps avg {avg:.2f} ms/step (min {min(times):.2f}, max {max(times):.2f}); "
              f"routed F32 ~{nb / 1e6:.1f} MB/step; effective {nb / (avg * 1e-3) / 1e9:.0f} GB/s",
              flush=True)

        ids0 = [int(i) for i in steps[0]]
        yref = np.zeros(H, np.float32)
        x0 = xs[0]
        for e in ids0:
            gate, up, down = load_expert(g, layer, e)
            h = gate @ x0
            h = h / (np.float32(1.0) + np.exp(-h)) * (up @ x0)
            yref += (down @ h) / np.float32(len(ids0))
        graph.start_token()
        y0 = graph.step(layer, x0, lambda _: [(e, 1.0 / len(ids0)) for e in ids0])
        acc = rel_max(y0, yref)
        print(f"L{layer}: step 0 vs NumPy fp32 rel_max {acc:.3e} (max |y| {np.abs(yref).max():.4f})",
              flush=True)
        print(f"L{layer}: residency {graph.residency.stats()}", flush=True)
    for e in used:
        b = blocks.pop(e)
        for ptr in (b.gate, b.up, b.down):
            eng._cu.cuMemFree_v2(eng.ct.c_uint64(ptr))
        eng._blocks.remove(b)
    return avg, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 39])
    args = ap.parse_args()
    g = GGUFFile(MODEL)
    trace = np.load("C:/Users/videl/Desktop/artlite-fork/qwen4_trace.npz")
    eng = RTXDriver()
    free, total = eng.mem_info()
    print(f"RTX: {total / 2**30:.2f} GiB total, {free / 2**30:.2f} GiB free", flush=True)
    check_experts(g, eng, args.layers[0])
    results = {}
    for layer in args.layers:
        results[layer] = run_layer(g, eng, trace, layer)
    eng.close()
    print("SUMMARY", {k: {"ms_step": round(v[0], 3), "rel_max": f"{v[1]:.2e}"} for k, v in results.items()})


if __name__ == "__main__":
    main()
