"""Real iGPU compute (OpenCL on Radeon 880M) + NPU<->iGPU sync via shared RAM.

1) OpenCL kernel on the Radeon 880M computes SiLU on 1M floats; check vs numpy and measure time.
2) Page-aligned shared buffer (VirtualAlloc) is used by OpenCL (CL_MEM_USE_HOST_PTR):
   the 880M computes SiLU on 4096 bf16 values in place, clFinish() synchronizes,
   then the NPU reads the same pointer via artlite Device.wrap_host_buffer (no copy).
   NPU output must match the normal NPU path applied to the iGPU result, bit for bit.
"""
import ctypes
from ctypes import c_void_p, c_uint32, c_uint64, c_int32, c_size_t, c_char_p, POINTER, byref
import time
import numpy as np
from ml_dtypes import bfloat16

import artlite
from tests.operators.elementwise import SiluOperator

cl = ctypes.WinDLL("OpenCL.dll")

cl.clGetPlatformIDs.argtypes = [c_uint32, POINTER(c_void_p), POINTER(c_uint32)]
cl.clGetPlatformIDs.restype = c_int32
cl.clGetPlatformInfo.argtypes = [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)]
cl.clGetPlatformInfo.restype = c_int32
cl.clGetDeviceIDs.argtypes = [c_void_p, c_uint64, c_uint32, POINTER(c_void_p), POINTER(c_uint32)]
cl.clGetDeviceIDs.restype = c_int32
cl.clGetDeviceInfo.argtypes = [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)]
cl.clGetDeviceInfo.restype = c_int32
cl.clCreateContext.argtypes = [c_void_p, c_uint32, POINTER(c_void_p), c_void_p, c_void_p, POINTER(c_int32)]
cl.clCreateContext.restype = c_void_p
cl.clCreateCommandQueue.argtypes = [c_void_p, c_void_p, c_uint64, POINTER(c_int32)]
cl.clCreateCommandQueue.restype = c_void_p
cl.clCreateProgramWithSource.argtypes = [c_void_p, c_uint32, POINTER(c_char_p), POINTER(c_size_t), POINTER(c_int32)]
cl.clCreateProgramWithSource.restype = c_void_p
cl.clBuildProgram.argtypes = [c_void_p, c_uint32, POINTER(c_void_p), c_char_p, c_void_p, c_void_p]
cl.clBuildProgram.restype = c_int32
cl.clGetProgramBuildInfo.argtypes = [c_void_p, c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)]
cl.clGetProgramBuildInfo.restype = c_int32
cl.clCreateKernel.argtypes = [c_void_p, c_char_p, POINTER(c_int32)]
cl.clCreateKernel.restype = c_void_p
cl.clCreateBuffer.argtypes = [c_void_p, c_uint64, c_size_t, c_void_p, POINTER(c_int32)]
cl.clCreateBuffer.restype = c_void_p
cl.clSetKernelArg.argtypes = [c_void_p, c_uint32, c_size_t, c_void_p]
cl.clSetKernelArg.restype = c_int32
cl.clEnqueueNDRangeKernel.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p, POINTER(c_size_t), POINTER(c_size_t),
                                      c_uint32, c_void_p, c_void_p]
cl.clEnqueueNDRangeKernel.restype = c_int32
cl.clFinish.argtypes = [c_void_p]
cl.clFinish.restype = c_int32
cl.clEnqueueMapBuffer.argtypes = [c_void_p, c_void_p, c_uint32, c_uint64, c_size_t, c_size_t, c_uint32, c_void_p, c_void_p, POINTER(c_int32)]
cl.clEnqueueMapBuffer.restype = c_void_p
cl.clReleaseMemObject.argtypes = [c_void_p]
cl.clReleaseKernel.argtypes = [c_void_p]
cl.clReleaseProgram.argtypes = [c_void_p]
cl.clReleaseCommandQueue.argtypes = [c_void_p]
cl.clReleaseContext.argtypes = [c_void_p]

def chk(rc, what):
    assert rc == 0, f"{what} rc={rc}"

# ---- pick AMD platform + Radeon 880M device ----
nplat = c_uint32(0)
chk(cl.clGetPlatformIDs(0, None, byref(nplat)), "clGetPlatformIDs count")
plats = (c_void_p * nplat.value)()
chk(cl.clGetPlatformIDs(nplat, plats, None), "clGetPlatformIDs")
plat = None
for i in range(nplat.value):
    buf = ctypes.create_string_buffer(256)
    chk(cl.clGetPlatformInfo(plats[i], 0x0902, 256, buf, None), "clGetPlatformInfo")
    name = buf.value.decode()
    print("OpenCL platform:", name)
    if "AMD" in name:
        plat = plats[i]
assert plat is not None, "AMD OpenCL platform not found"
ndev = c_uint32(0)
chk(cl.clGetDeviceIDs(plat, 4, 0, None, byref(ndev)), "clGetDeviceIDs count")  # CL_DEVICE_TYPE_GPU=4
devs = (c_void_p * ndev.value)()
chk(cl.clGetDeviceIDs(plat, 4, ndev, devs, None), "clGetDeviceIDs")
dev_cl = None
for i in range(ndev.value):
    buf = ctypes.create_string_buffer(256)
    chk(cl.clGetDeviceInfo(devs[i], 0x102B, 256, buf, None), "clGetDeviceInfo")
    name = buf.value.decode()
    print("OpenCL device:", name)
    if "880M" in name or "gfx1150" in name:
        dev_cl = devs[i]
assert dev_cl is not None, "Radeon 880M (gfx1150) not found in OpenCL"
cu = c_uint32(0)
chk(cl.clGetDeviceInfo(dev_cl, 0x1002, 4, byref(cu), None), "clGetDeviceInfo CU")  # CL_DEVICE_MAX_COMPUTE_UNITS
print("Radeon 880M OpenCL compute units:", cu.value)

errc = c_int32(0)
ctx = cl.clCreateContext(None, 1, (c_void_p * 1)(dev_cl), None, None, byref(errc))
chk(errc.value, "clCreateContext")
queue = cl.clCreateCommandQueue(ctx, dev_cl, 0, byref(errc))
chk(errc.value, "clCreateCommandQueue")

SRC = rb"""
inline float bf2f(ushort b) { return as_float((uint)b << 16); }
inline ushort f2bf(float f) {
    uint u = as_uint(f);
    u += 0x7fff + ((u >> 16) & 1);
    return (ushort)(u >> 16);
}
__kernel void silu_f32(__global const float* x, __global float* o, uint n) {
    uint i = get_global_id(0);
    if (i < n) { float v = x[i]; o[i] = (v / (1.0f + exp(-v))); }
}
__kernel void silu_bf16(__global ushort* buf, uint n) {
    uint i = get_global_id(0);
    if (i < n) { float v = bf2f(buf[i]); buf[i] = f2bf(v / (1.0f + exp(-v))); }
}
"""
src = c_char_p(SRC)
length = c_size_t(len(SRC))
prog = cl.clCreateProgramWithSource(ctx, 1, byref(src), byref(length), byref(errc))
chk(errc.value, "clCreateProgramWithSource")
rc = cl.clBuildProgram(prog, 1, (c_void_p * 1)(dev_cl), None, None, None)
if rc != 0:
    log = ctypes.create_string_buffer(8192)
    cl.clGetProgramBuildInfo(prog, dev_cl, 0x1183, 8192, log, None)
    raise RuntimeError("clBuildProgram failed: %s" % log.value.decode(errors="replace"))
k_f32 = cl.clCreateKernel(prog, b"silu_f32", byref(errc)); chk(errc.value, "kernel silu_f32")
k_bf16 = cl.clCreateKernel(prog, b"silu_bf16", byref(errc)); chk(errc.value, "kernel silu_bf16")

# ---- 1) real iGPU compute + benchmark (1M floats) ----
N = 1 << 20
x = (np.linspace(-8, 8, N, dtype=np.float32)).astype(np.float32)
ref = (x / (1.0 + np.exp(-x))).astype(np.float32)
m_x = cl.clCreateBuffer(ctx, 1 | 32, N * 4, c_void_p(x.ctypes.data), byref(errc)); chk(errc.value, "buf x")  # READ_WRITE|COPY
m_o = cl.clCreateBuffer(ctx, 1, N * 4, None, byref(errc)); chk(errc.value, "buf o")
chk(cl.clSetKernelArg(k_f32, 0, 8, byref(c_void_p(m_x))), "arg0")
chk(cl.clSetKernelArg(k_f32, 1, 8, byref(c_void_p(m_o))), "arg1")
chk(cl.clSetKernelArg(k_f32, 2, 4, byref(c_uint32(N))), "arg2")
gws = c_size_t(N)
for _ in range(3):
    chk(cl.clEnqueueNDRangeKernel(queue, k_f32, 1, None, byref(gws), None, 0, None, None), "ndrange f32")
    chk(cl.clFinish(queue), "clFinish warmup")
times = []
for _ in range(15):
    t0 = time.perf_counter()
    chk(cl.clEnqueueNDRangeKernel(queue, k_f32, 1, None, byref(gws), None, 0, None, None), "ndrange f32")
    chk(cl.clFinish(queue), "clFinish")
    times.append((time.perf_counter() - t0) * 1e3)
out = np.empty(N, dtype=np.float32)
cl.clEnqueueReadBuffer.argtypes = [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t, c_void_p, c_uint32, c_void_p, c_void_p]
cl.clEnqueueReadBuffer.restype = c_int32
chk(cl.clEnqueueReadBuffer(queue, m_o, 1, 0, N * 4, c_void_p(out.ctypes.data), 0, None, None), "read")
maxerr = float(np.max(np.abs(out - ref)))
print("iGPU OpenCL SiLU f32: N=%d max_abs_err=%.3e median=%.3f ms" % (N, maxerr, float(np.median(times))))
assert maxerr < 1e-4, maxerr
cl.clReleaseMemObject(m_x); cl.clReleaseMemObject(m_o)

# ---- 2) shared RAM: iGPU computes, clFinish sync, NPU reads same pointer ----
NBYTES = 8192
NBF = NBYTES // 2
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.VirtualAlloc.restype = c_void_p
k32.VirtualAlloc.argtypes = [c_void_p, c_size_t, c_uint32, c_uint32]
k32.VirtualFree.argtypes = [c_void_p, c_size_t, c_uint32]
ptr = k32.VirtualAlloc(None, NBYTES, 0x1000 | 0x2000, 0x04)  # COMMIT|RESERVE, READWRITE
assert ptr is not None and ptr % 4096 == 0, "VirtualAlloc failed"

rng = np.random.default_rng(1234)
vals = rng.standard_normal(NBF).astype(np.float32)
# bf16 round input on CPU
u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)  # truncation is fine for test input
ctypes.memmove(ptr, u16.ctypes.data, NBYTES)
in_bf = np.frombuffer(ctypes.string_at(ptr, NBYTES), dtype=np.uint16).view(bfloat16)

m_buf = cl.clCreateBuffer(ctx, 1 | 8, NBYTES, c_void_p(ptr), byref(errc)); chk(errc.value, "buf use_host_ptr")  # READ_WRITE|USE_HOST_PTR
chk(cl.clSetKernelArg(k_bf16, 0, 8, byref(c_void_p(m_buf))), "arg0 bf16")
chk(cl.clSetKernelArg(k_bf16, 1, 4, byref(c_uint32(NBF))), "arg1 bf16")
gws2 = c_size_t(NBF)
chk(cl.clEnqueueNDRangeKernel(queue, k_bf16, 1, None, byref(gws2), None, 0, None, None), "ndrange bf16")
chk(cl.clFinish(queue), "clFinish bf16")  # explicit NPU<->iGPU sync point
mapp = cl.clEnqueueMapBuffer(queue, m_buf, 1, 1, 0, NBYTES, 0, None, None, byref(errc))
chk(errc.value, "clEnqueueMapBuffer")
print("OpenCL USE_HOST_PTR map ptr=0x%x shared ptr=0x%x same=%s" % (mapp or 0, ptr, int(mapp == ptr)))
igpu_bytes = ctypes.string_at(ptr, NBYTES)
igpu_u16 = np.frombuffer(igpu_bytes, dtype=np.uint16).copy()
igpu_bf = igpu_u16.view(bfloat16)
# CPU check of iGPU result
ref_igpu = (in_bf.astype(np.float32) / (1.0 + np.exp(-in_bf.astype(np.float32)))).astype(bfloat16)
n_diff = int((igpu_bf.view(np.uint16) != ref_igpu.view(np.uint16)).sum())
print("iGPU bf16 SiLU on 4096 values: mismatches vs CPU bf16 ref (<=2 ULP ok):", n_diff)

# NPU reads the same pointer, no copy
dev = artlite.Device()
op = SiluOperator(size=NBF, num_columns=1).compile(device=dev)
# normal NPU path on the iGPU output (also creates the hardware context)
ref_npu = op.run(igpu_bf).copy()

ext = dev.wrap_host_buffer(ptr, NBYTES)
ext.sync_to_device()
print("wrapped iGPU buffer in XRT/Artlite: paddr=0x%x" % ext.paddr)

class FakeTensor:
    def __init__(self, raw_buf): self._raw = raw_buf

out_t = artlite.empty((NBF,), dtype=bfloat16, device=dev)
op._program.dispatch(FakeTensor(ext), out_t)
npu_from_igpu = out_t.numpy().copy()
same = np.array_equal(npu_from_igpu.view(np.uint16), ref_npu.view(np.uint16))
print("NPU output from iGPU-computed buffer bit-identical to NPU normal path:", same)
assert same

# buffer content unchanged after NPU read
assert ctypes.string_at(ptr, NBYTES) == igpu_bytes
print("shared buffer unchanged after NPU read: True")

cl.clReleaseMemObject(m_buf)
cl.clReleaseKernel(k_f32); cl.clReleaseKernel(k_bf16); cl.clReleaseProgram(prog)
cl.clReleaseCommandQueue(queue); cl.clReleaseContext(ctx)
k32.VirtualFree(ptr, 0, 0x8000)
print("OK: iGPU compute + clFinish sync + direct NPU read (no copy)", flush=True)
