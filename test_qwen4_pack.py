import time, os
import numpy as np
from artlite import _native
from artlite.decode.image import _pack_tiles
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig
from artlite.moe import pool as P
from models.qwen35.image import QwenImage

PATH = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
C = 32
g = GGUFFile(PATH)
cfg = QwenConfig.from_gguf(g)
full = QwenImage(g, cfg, mtp=False)
pooled = QwenImage(g, cfg, mtp=False, pool=C)
print("full %.2f GB, pooled(%d) %.2f GB, run_bytes %d" % (full.nbytes/1e9, C, pooled.nbytes/1e9, pooled.run_bytes), flush=True)
out = np.zeros(pooled.nbytes, np.uint8)
pool = P.ExpertPool(pooled, g, out, 0, direct=False)
for L in (pool.layers[0], pool.layers[-1]):
    first = next(r for r in full.slabs if r.layer == L)
    lo = first.offset
    hi = max(r.offset + r.cols * r.col_stride for r in full.slabs if r.layer == L)
    blocks = [(*x[:8], x[8] - lo, *x[9:]) for r in full.slabs if r.layer == L for b in r.blocks
              for x in full._native_blocks(r, b)]
    resident = np.zeros(hi - lo, np.uint8)
    t0 = time.time(); _pack_tiles(resident, blocks); t_ref = time.time()-t0
    n = 2 * first.col_stride
    places = [(17, pool.slot_at(L, 3)), (200, pool.slot_at(L, C - 1))]
    t0 = time.time(); pool.pack(L, places[:1], step=True); t_cold = time.time()-t0
    t0 = time.time(); pool.pack(L, places[1:], few=True, release=False); t_warm = time.time()-t0
    ok = True
    for e, at in places:
        eq = np.array_equal(out[at:at+n], resident[e*n:(e+1)*n])
        nz = bool(out[at:at+n].any())
        ok = ok and eq and nz
        print("layer %d expert %d: equal=%s nonzero=%s slot=%d" % (L, e, eq, nz, (at - 0) % pooled.nbytes), flush=True)
    print("layer %d: ref pack %.1f ms, 1st pack %.1f ms, 2nd pack %.1f ms" % (L, t_ref*1e3, t_cold*1e3, t_warm*1e3), flush=True)
    del resident
    assert ok
print("OK: Qwen4 expert bytes from the file packed into NPU pool slots match the resident layout")
