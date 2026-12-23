"""Is the NPU really reading the external memory, not a copy made by XRT?

Change the external buffer after wrap_host_buffer + first dispatch, flush its cache lines (sync_to_device,
which for a data buffer only CLFLUSHes), dispatch again, and compare with the NPU output of the new bytes
through the normal buffer path.
"""
import ctypes
import numpy as np
from ml_dtypes import bfloat16
import artlite
from tests.operators.elementwise import SiluOperator

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32]

N = 4096
NBYTES = N * 2
dev = artlite.Device()
op = SiluOperator(size=N, num_columns=1).compile(device=dev)

addr = k32.VirtualAlloc(None, NBYTES, 0x1000 | 0x2000, 0x04)
assert addr
ext = dev.wrap_host_buffer(addr, NBYTES)

class FakeTensor:
    def __init__(self, raw_buf):
        self._raw = raw_buf

def run_ext():
    out_t = artlite.empty((N,), dtype=bfloat16, device=dev)
    op._program.dispatch(FakeTensor(ext), out_t)
    return out_t.numpy().copy()

def put(arr):
    b = np.ascontiguousarray(arr).view(np.uint8)
    ctypes.memmove(addr, b.ctypes.data, NBYTES)
    ext.sync_to_device()

a = np.linspace(-2.0, 2.0, N, dtype=np.float32).astype(bfloat16)
put(a)
out_a_ext = run_ext()
print("ext paddr=0x%x" % ext.paddr, flush=True)
out_a_norm = op.run(a).copy()
print("pattern A: ext==normal:", np.array_equal(out_a_ext.view(np.uint16), out_a_norm.view(np.uint16)), flush=True)

b = np.linspace(10.0, -10.0, N, dtype=np.float32).astype(bfloat16)
put(b)
out_b_ext = run_ext()
out_b_norm = op.run(b).copy()
print("pattern B: ext==normal:", np.array_equal(out_b_ext.view(np.uint16), out_b_norm.view(np.uint16)), flush=True)
print("pattern B ext != pattern A ext:", not np.array_equal(out_a_ext.view(np.uint16), out_b_ext.view(np.uint16)), flush=True)
print("ext first 4:", out_b_ext[:4].tolist(), "normal B first 4:", out_b_norm[:4].tolist(), flush=True)

# normal Artlite buffers' paddr
nb = dev.alloc_host_buffer(NBYTES)
print("normal buffer paddr=0x%x, ext paddr=0x%x, same=%s" % (nb.paddr, ext.paddr, nb.paddr == ext.paddr), flush=True)
k32.VirtualFree(addr, 0, 0x8000)
