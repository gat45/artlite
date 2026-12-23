"""RTX 5070 (CUDA driver API, no torch) H2D / D2H / D2D bandwidth microbench (phase B).

Uses nvcuda.dll directly through ctypes. Measures 16 MiB and 128 MiB transfers on the
default stream with CUDA events (median of 20 runs after 3 warmups).
"""
import ctypes
from ctypes import c_void_p, c_int, c_uint64, c_size_t, byref
import time

cu = ctypes.WinDLL("nvcuda.dll")

cu.cuInit.argtypes = [ctypes.c_uint]
cu.cuInit.restype = c_int
cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
cu.cuDeviceGet.restype = c_int
cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, c_int, c_int]
cu.cuDeviceGetName.restype = c_int
cu.cuDeviceTotalMem_v2.argtypes = [ctypes.POINTER(c_size_t), c_int]
cu.cuDeviceTotalMem_v2.restype = c_int
cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(c_void_p), ctypes.c_uint, c_int]
cu.cuCtxCreate_v2.restype = c_int
cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_uint64), c_size_t]
cu.cuMemAlloc_v2.restype = c_int
cu.cuMemFree_v2.argtypes = [c_uint64]
cu.cuMemFree_v2.restype = c_int
cu.cuMemcpyHtoD_v2.argtypes = [c_uint64, c_void_p, c_size_t]
cu.cuMemcpyHtoD_v2.restype = c_int
cu.cuMemcpyDtoH_v2.argtypes = [c_void_p, c_uint64, c_size_t]
cu.cuMemcpyDtoH_v2.restype = c_int
cu.cuMemcpyDtoD_v2.argtypes = [c_uint64, c_uint64, c_size_t]
cu.cuMemcpyDtoD_v2.restype = c_int
cu.cuCtxSynchronize.argtypes = []
cu.cuCtxSynchronize.restype = c_int
cu.cuMemGetInfo_v2.argtypes = [ctypes.POINTER(c_size_t), ctypes.POINTER(c_size_t)]
cu.cuMemGetInfo_v2.restype = c_int
cu.cuEventCreate.argtypes = [ctypes.POINTER(c_void_p), ctypes.c_uint]
cu.cuEventCreate.restype = c_int
cu.cuEventRecord.argtypes = [c_void_p, c_void_p]
cu.cuEventRecord.restype = c_int
cu.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), c_void_p, c_void_p]
cu.cuEventElapsedTime.restype = c_int
cu.cuEventSynchronize.argtypes = [c_void_p]
cu.cuEventSynchronize.restype = c_int


def chk(rc, what):
    assert rc == 0, f"{what} rc={rc}"


chk(cu.cuInit(0), "cuInit")
dev = c_int(0)
chk(cu.cuDeviceGet(byref(dev), 0), "cuDeviceGet")
name = ctypes.create_string_buffer(128)
chk(cu.cuDeviceGetName(name, 128, dev), "cuDeviceGetName")
tot = c_size_t(0)
chk(cu.cuDeviceTotalMem_v2(byref(tot), dev), "cuDeviceTotalMem")
ctx = c_void_p()
chk(cu.cuCtxCreate_v2(byref(ctx), 0, dev), "cuCtxCreate")
free, total = c_size_t(0), c_size_t(0)
chk(cu.cuMemGetInfo_v2(byref(free), byref(total)), "cuMemGetInfo")
print(f"CUDA device: {name.value.decode()} total={tot.value/2**30:.2f} GiB free={free.value/2**30:.2f} GiB")

N = 128 << 20
d_a = c_uint64(0)
d_b = c_uint64(0)
chk(cu.cuMemAlloc_v2(byref(d_a), N), "alloc a")
chk(cu.cuMemAlloc_v2(byref(d_b), N), "alloc b")
host = (ctypes.c_char * N)()

ev0, ev1 = c_void_p(), c_void_p()
chk(cu.cuEventCreate(byref(ev0), 0), "ev0")
chk(cu.cuEventCreate(byref(ev1), 0), "ev1")


def bench(fn, nbytes, reps=20, warm=3):
    for _ in range(warm):
        chk(fn(), "warm")
    chk(cu.cuCtxSynchronize(), "sync")
    xs = []
    for _ in range(reps):
        chk(cu.cuEventRecord(ev0, None), "rec0")
        chk(fn(), "fn")
        chk(cu.cuEventRecord(ev1, None), "rec1")
        chk(cu.cuEventSynchronize(ev1), "evsync")
        ms = ctypes.c_float(0.0)
        chk(cu.cuEventElapsedTime(byref(ms), ev0, ev1), "elapsed")
        xs.append(ms.value)
    xs.sort()
    ms = xs[len(xs) // 2]
    return nbytes / (ms * 1e-3) / 1e9, ms


for mb in (16, 128):
    n = mb << 20
    hp = ctypes.cast(host, c_void_p)
    h2d, m1 = bench(lambda n=n, hp=hp: cu.cuMemcpyHtoD_v2(d_a, hp, n), n)
    d2h, m2 = bench(lambda n=n: cu.cuMemcpyDtoH_v2(hp, d_b, n), n)
    d2d, m3 = bench(lambda n=n: cu.cuMemcpyDtoD_v2(d_a, d_b, n), n)
    print(f"{mb} MiB: H2D {h2d:.1f} GB/s ({m1:.2f} ms) | D2H {d2h:.1f} GB/s ({m2:.2f} ms) | "
          f"D2D {d2d:.1f} GB/s ({m3:.2f} ms)")

# DDR of the host through the same buffer (memcpy in Python C)
buf2 = (ctypes.c_char * N)()
for _ in range(3):
    ctypes.memmove(buf2, host, N)
t = time.perf_counter()
for _ in range(5):
    ctypes.memmove(buf2, host, N)
dt = (time.perf_counter() - t) / 5
print(f"Host memcpy 128 MiB: {2 * N / dt / 1e9:.1f} GB/s (read+write)")
cu.cuMemFree_v2(d_a)
cu.cuMemFree_v2(d_b)
