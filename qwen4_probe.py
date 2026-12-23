import sys, os, time
from artlite.gguf_model import GGUFFile
from artlite.model_config import QwenConfig, qwen4_gguf
from models.qwen35.image import QwenImage
p = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
t0=time.time()
g = GGUFFile(p)
print("arch", g.arch, "files", g.files, "open %.2fs" % (time.time()-t0), flush=True)
cfg = QwenConfig.from_gguf(g)
print("layers", cfg.num_hidden_layers, "experts", cfg.n_experts, "engram", cfg.engram, "nbytes? ", getattr(g,'nbytes',None), flush=True)
for C in (0, 32, 128):
    t0=time.time()
    img = QwenImage(g, cfg, mtp=False, pool=C) if C else QwenImage(g, cfg, mtp=False)
    print("pool", C, "nbytes %.2f GB" % (img.nbytes/1e9), "run_bytes", getattr(img,'run_bytes',None), "staging", getattr(img,'staging',None), "calc %.2fs" % (time.time()-t0), flush=True)
# expert tensor sizes
t = g.tensor("blk.0.ffn_gate_exps.weight") if "blk.0.ffn_gate_exps.weight" in g else None
print("sample tensor", t.qtype if t else None, t.shape if t else None, (t.raw.nbytes if t else 0), flush=True)
