"""Proof: the NPU reads expert bytes straight from the Qwen4 GGUF file mapping.

The file is the same shard PolyStrata maps (`strata-poly --model ...gguf`, no
experts.bin in its pack). We map a small window inside an expert tensor with a
copy-on-write view (PAGE_WRITECOPY / FILE_MAP_COPY): physical pages are the OS
file-cache pages shared with PolyStrata until written, and we never write.

Findings:
- a pure read-only view (FILE_MAP_READ) is refused by xrt::ext::bo on Windows
  (the localized error text even breaks nanobind's UTF-8 decode);
- a copy-on-write view is accepted, paddr 0x15000, no copy.

Usage: python test_gguf_mmap_npu.py
"""
import ctypes, time, hashlib
import numpy as np
from ml_dtypes import bfloat16

import artlite
from tests.operators.elementwise import SiluOperator
from artlite.gguf_model import GGUFFile

PATH = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
NAME = "blk.0.ffn_gate_exps.weight"
NBYTES = 8192
N = NBYTES // 2

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = ctypes.c_void_p
k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
k32.CreateFileMappingW.restype = ctypes.c_void_p
k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
k32.CloseHandle.argtypes = [ctypes.c_void_p]

class IO_COUNTERS(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                 "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.GetProcessIoCounters.argtypes = [ctypes.c_void_p, ctypes.POINTER(IO_COUNTERS)]
k32.GetProcessIoCounters.restype = ctypes.c_int
def io_reads():
    c = IO_COUNTERS()
    assert k32.GetProcessIoCounters(k32.GetCurrentProcess(), c)
    return c.ReadOperationCount, c.ReadTransferCount

g = GGUFFile(PATH)
idx_file, off = g.location(NAME)
path, maparr = g.files[idx_file]
tensor_bytes = g.tensor_info[NAME][3]
art_base = np.asarray(maparr).ctypes.data
print("tensor %s: file #%d %s" % (NAME, idx_file, path), flush=True)
print("tensor_off=%d (0x%x) bytes=%d" % (off, off, tensor_bytes), flush=True)

# 64 KiB-aligned window inside the tensor (MapViewOfFile needs a 64 KiB offset)
OFF = (off + 0xFFFF) & ~0xFFFF
delta = OFF - off
VIEW = 0x4000
assert OFF + VIEW <= off + tensor_bytes
GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 0x1, 3
PAGE_WRITECOPY, FILE_MAP_COPY = 0x08, 0x0001
f = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, 0, None)
assert f not in (0, ctypes.c_void_p(-1).value), "CreateFileW failed %d" % ctypes.get_last_error()
h = k32.CreateFileMappingW(f, None, PAGE_WRITECOPY, 0, 0, None)
assert h, "CreateFileMappingW failed %d" % ctypes.get_last_error()
ptr = k32.MapViewOfFile(h, FILE_MAP_COPY, OFF >> 32, OFF & 0xFFFFFFFF, VIEW)
assert ptr, "MapViewOfFile failed %d" % ctypes.get_last_error()
assert ptr % 0x10000 == 0
print("copy-on-write view: file_off=%d (64K-aligned) ptr=0x%x delta_from_tensor=%d" % (OFF, ptr, delta), flush=True)

# touch the mapped pages: no disk read means the pages were already in RAM (file cache)
r0, b0 = io_reads()
t0 = time.perf_counter()
raw = ctypes.string_at(ptr, NBYTES)
t1 = time.perf_counter()
r1, b1 = io_reads()
print("read mapped slice: %.1f us, io reads +%d ops +%d bytes" % ((t1 - t0) * 1e6, r1 - r0, b1 - b0), flush=True)
print("slice sha256[:16]=%s first16=%s" % (hashlib.sha256(raw).hexdigest()[:16], raw[:16].hex()), flush=True)
assert ctypes.string_at(art_base + OFF, NBYTES) == raw, "view differs from Artlite's mapping"
print("bytes identical to Artlite's own GGUF mapping: True", flush=True)

dev = artlite.Device()
op = SiluOperator(size=N, num_columns=1).compile(device=dev)

# reference: normal Artlite buffer path (copies into an Artlite host buffer)
ref = op.run(np.frombuffer(raw, dtype=np.uint8).view(bfloat16)).copy()

# direct: NPU reads the file mapping at ptr, no copy
ext = dev.wrap_host_buffer(ptr, NBYTES)
ext.sync_to_device()
print("wrapped: paddr=0x%x" % ext.paddr, flush=True)
class FakeTensor:
    def __init__(self, raw_buf): self._raw = raw_buf
out_t = artlite.empty((N,), dtype=bfloat16, device=dev)
op._program.dispatch(FakeTensor(ext), out_t)
out = out_t.numpy().copy()

print("normal NPU output[:64]: %s" % ref.view(np.uint16).tobytes().hex()[:64], flush=True)
print("direct NPU output[:64]: %s" % out.view(np.uint16).tobytes().hex()[:64], flush=True)
same = np.array_equal(ref.view(np.uint16), out.view(np.uint16))
print("bit-identical:", same, flush=True)
assert same
assert ctypes.string_at(ptr, NBYTES) == raw, "mapping content changed"
print("OK: NPU read expert bytes straight from the GGUF file mapping (no copy)", flush=True)
k32.UnmapViewOfFile(ptr); k32.CloseHandle(h); k32.CloseHandle(f)
