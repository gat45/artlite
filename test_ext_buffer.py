"""Proof: an existing RAM buffer (external host memory) is used directly by an NPU kernel.

The buffer holds the first 8192 bytes of the Qwen4 GGUF expert tensor blk.0.ffn_gate_exps.weight.
1) normal path: bytes copied into an Artlite host buffer -> NPU SiluOperator.
2) external path: same bytes in a VirtualAlloc buffer wrapped by Device.wrap_host_buffer -> same NPU kernel.
The two NPU outputs must be bit-identical.
"""
import ctypes
import numpy as np
from ml_dtypes import bfloat16

import artlite
from tests.operators.elementwise import SiluOperator
from artlite.gguf_model import GGUFFile

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]

PATH = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
NBYTES = 8192  # 4096 bf16 values
N = NBYTES // 2

# 1) expert bytes from the Qwen4 GGUF (already in RAM: file page cache / copied here)
g = GGUFFile(PATH)
raw = np.asarray(g.tensor("blk.0.ffn_gate_exps.weight").raw).reshape(-1)[:NBYTES].copy()
print("expert bytes: first 16 =", raw[:16].tolist(), flush=True)

dev = artlite.Device()
op = SiluOperator(size=N, num_columns=1).compile(device=dev)
print("SiluOperator compiled", flush=True)

# normal Artlite buffer path
inp = raw.view(bfloat16)
normal_out = op.run(inp).copy()
print("normal NPU output: first 4 =", normal_out[:4].tolist(), flush=True)

# external RAM buffer path
addr = k32.VirtualAlloc(None, NBYTES, 0x1000 | 0x2000, 0x04)  # MEM_COMMIT|MEM_RESERVE, PAGE_READWRITE
assert addr, "VirtualAlloc failed"
assert addr % 4096 == 0
ctypes.memmove(addr, raw.ctypes.data, NBYTES)
ext = dev.wrap_host_buffer(addr, NBYTES)
ext.sync_to_device()  # flush the CPU cache lines the NPU DMA does not snoop
print("external buffer wrapped: paddr=0x%x host=0x%x" % (ext.paddr, addr), flush=True)

class FakeTensor:
    def __init__(self, raw_buf):
        self._raw = raw_buf

out_t = artlite.empty((N,), dtype=bfloat16, device=dev)
op._program.dispatch(FakeTensor(ext), out_t)
ext_out = out_t.numpy().copy()
print("external NPU output: first 4 =", ext_out[:4].tolist(), flush=True)

same = np.array_equal(normal_out.view(np.uint16), ext_out.view(np.uint16))
print("bit-identical to normal buffer path:", same, flush=True)
assert same, "external buffer result differs"
assert ext_out.view(np.uint16).tobytes() == normal_out.view(np.uint16).tobytes()

# verify the NPU did not alter the input buffer
after = ctypes.string_at(addr, NBYTES)
print("external input unchanged after NPU read:", after == raw.tobytes(), flush=True)
assert after == raw.tobytes()

k32.VirtualFree(addr, 0, 0x8000)
print("OK: NPU kernel read the external RAM buffer directly (no copy into an Artlite buffer)", flush=True)
