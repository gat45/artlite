"""Try which file-mapping type XRT/user-memory accepts for the Qwen4 GGUF slice."""
import ctypes, artlite, numpy as np
from ml_dtypes import bfloat16
from tests.operators.elementwise import SiluOperator
_dev = artlite.Device()
_op = SiluOperator(size=4096, num_columns=1).compile(device=_dev)
_op.run(np.zeros(4096, dtype=bfloat16))

PATH = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
OFF = 951779328  # 64K-aligned, inside blk.0.ffn_gate_exps.weight
SIZE = 0x4000

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = ctypes.c_void_p
k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
k32.CreateFileMappingW.restype = ctypes.c_void_p
k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
k32.CloseHandle.argtypes = [ctypes.c_void_p]

GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
SHARE = 0x1 | 0x2  # FILE_SHARE_READ | FILE_SHARE_WRITE
OPEN_EXISTING = 3
PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY = 0x02, 0x04, 0x08
FILE_MAP_READ, FILE_MAP_WRITE, FILE_MAP_COPY = 0x0004, 0x0002, 0x0001

def attempt(name, access, mapping_prot, view_prot):
    f = k32.CreateFileW(PATH, access, SHARE, None, OPEN_EXISTING, 0, None)
    if f in (0, ctypes.c_void_p(-1).value):
        print(name, ": CreateFile failed", ctypes.get_last_error(), flush=True); return
    h = k32.CreateFileMappingW(f, None, mapping_prot, 0, 0, None)
    if not h:
        print(name, ": CreateFileMapping failed", ctypes.get_last_error(), flush=True)
        k32.CloseHandle(f); return
    ptr = k32.MapViewOfFile(h, view_prot, OFF >> 32, OFF & 0xFFFFFFFF, SIZE)
    if not ptr:
        print(name, ": MapViewOfFile failed", ctypes.get_last_error(), flush=True)
        k32.CloseHandle(h); k32.CloseHandle(f); return
    print(name, ": view ptr=0x%x" % ptr, flush=True)
    dev = _dev
    try:
        ext = dev.wrap_host_buffer(ptr, SIZE)
        ext.sync_to_device()
        print(name, ": paddr=0x%x" % ext.paddr, "OK", flush=True)
    except Exception as e:
        print(name, ": wrap failed:", type(e).__name__, str(e)[:120], flush=True)
    k32.UnmapViewOfFile(ptr); k32.CloseHandle(h); k32.CloseHandle(f)

attempt("READONLY", GENERIC_READ, PAGE_READONLY, FILE_MAP_READ)
attempt("WRITECOPY", GENERIC_READ, PAGE_WRITECOPY, FILE_MAP_COPY)
attempt("READWRITE", GENERIC_READ | GENERIC_WRITE, PAGE_READWRITE, FILE_MAP_READ | FILE_MAP_WRITE)
