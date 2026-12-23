"""iGPU (Radeon 880M, OpenCL) memory bandwidth microbench for the convergence plan (phase B).

Measures, on a 128 MiB buffer:
- device copy (DDR read + write) through clEnqueueCopyBuffer
- host -> device write and device -> host read (non-pinned, as a staging copy)
- read-only kernel stream (device -> DDR read only)
"""
import ctypes
from ctypes import c_void_p, c_uint32, c_uint64, c_size_t, c_int32, c_char_p, POINTER, byref
import time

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
cl.clCreateBuffer.argtypes = [c_void_p, c_uint64, c_size_t, c_void_p, POINTER(c_int32)]
cl.clCreateBuffer.restype = c_void_p
cl.clEnqueueCopyBuffer.argtypes = [c_void_p, c_void_p, c_void_p, c_size_t, c_size_t, c_size_t, c_uint32, c_void_p, c_void_p]
cl.clEnqueueCopyBuffer.restype = c_int32
cl.clEnqueueWriteBuffer.argtypes = [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t, c_void_p, c_uint32, c_void_p, c_void_p]
cl.clEnqueueWriteBuffer.restype = c_int32
cl.clEnqueueReadBuffer.argtypes = [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t, c_void_p, c_uint32, c_void_p, c_void_p]
cl.clEnqueueReadBuffer.restype = c_int32
cl.clFinish.argtypes = [c_void_p]
cl.clFinish.restype = c_int32
cl.clCreateProgramWithSource.argtypes = [c_void_p, c_uint32, POINTER(c_char_p), POINTER(c_size_t), POINTER(c_int32)]
cl.clCreateProgramWithSource.restype = c_void_p
cl.clBuildProgram.argtypes = [c_void_p, c_uint32, POINTER(c_void_p), c_char_p, c_void_p, c_void_p]
cl.clBuildProgram.restype = c_int32
cl.clCreateKernel.argtypes = [c_void_p, c_char_p, POINTER(c_int32)]
cl.clCreateKernel.restype = c_void_p
cl.clSetKernelArg.argtypes = [c_void_p, c_uint32, c_size_t, c_void_p]
cl.clSetKernelArg.restype = c_int32
cl.clEnqueueNDRangeKernel.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p, POINTER(c_size_t), POINTER(c_size_t),
                                      c_uint32, c_void_p, c_void_p]
cl.clEnqueueNDRangeKernel.restype = c_int32


def chk(rc, what):
    assert rc == 0, f"{what} rc={rc}"


nplat = c_uint32(0)
chk(cl.clGetPlatformIDs(0, None, byref(nplat)), "platform count")
plats = (c_void_p * nplat.value)()
chk(cl.clGetPlatformIDs(nplat, plats, None), "platforms")
plat = None
for i in range(nplat.value):
    buf = ctypes.create_string_buffer(256)
    chk(cl.clGetPlatformInfo(plats[i], 0x0902, 256, buf, None), "platform info")
    if b"AMD" in buf.value:
        plat = plats[i]
assert plat is not None
ndev = c_uint32(0)
chk(cl.clGetDeviceIDs(plat, 4, 0, None, byref(ndev)), "device count")
devs = (c_void_p * ndev.value)()
chk(cl.clGetDeviceIDs(plat, 4, ndev, devs, None), "devices")
dev = None
for i in range(ndev.value):
    buf = ctypes.create_string_buffer(256)
    chk(cl.clGetDeviceInfo(devs[i], 0x102B, 256, buf, None), "device info")
    if b"880M" in buf.value or b"gfx1150" in buf.value:
        dev = devs[i]
assert dev is not None
err = c_int32(0)
ctx = cl.clCreateContext(None, 1, (c_void_p * 1)(dev), None, None, byref(err))
chk(err.value, "context")
q = cl.clCreateCommandQueue(ctx, dev, 0, byref(err))
chk(err.value, "queue")

N = 128 << 20
bufs = [cl.clCreateBuffer(ctx, 1, N, None, byref(err)) for _ in range(2)]
chk(err.value, "buffer")
host = (ctypes.c_char * (16 << 20))()
small = 16 << 20


def bench(fn, bytes_moved, reps=20, warm=3):
    for _ in range(warm):
        fn()
    chk(cl.clFinish(q), "finish")
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    chk(cl.clFinish(q), "finish")
    dt = (time.perf_counter() - t) / reps
    return bytes_moved / dt / 1e9


bw_copy = bench(lambda: chk(cl.clEnqueueCopyBuffer(q, bufs[0], bufs[1], 0, 0, N, 0, None, None), "copy"), 2 * N)
bw_wr = bench(lambda: chk(cl.clEnqueueWriteBuffer(q, bufs[0], 0, 0, small, host, 0, None, None), "write"), small)
bw_rd = bench(lambda: chk(cl.clEnqueueReadBuffer(q, bufs[1], 0, 0, small, host, 0, None, None), "read"), small)
print(f"iGPU buffer copy 128 MiB: {bw_copy:.1f} GB/s (read+write)")
print(f"iGPU H2D write 16 MiB: {bw_wr:.1f} GB/s; D2H read 16 MiB: {bw_rd:.1f} GB/s")

# read-only kernel stream: sum reduces bytes read from DDR
SRC = br"""
__kernel void stream_read(__global const float4* a, __global float* out, uint n) {
    uint i = get_global_id(0);
    float s = 0.0f;
    uint stride = get_global_size(0);
    for (uint k = i; k < n; k += stride) { float4 v = a[k]; s += v.x + v.y + v.z + v.w; }
    if (s == 1234567.0f) out[0] = s;
}
"""
src = c_char_p(SRC)
length = c_size_t(len(SRC))
prog = cl.clCreateProgramWithSource(ctx, 1, byref(src), byref(length), byref(err))
chk(err.value, "program")
chk(cl.clBuildProgram(prog, 1, (c_void_p * 1)(dev), None, None, None), "build")
k = cl.clCreateKernel(prog, b"stream_read", byref(err))
chk(err.value, "kernel")
outb = cl.clCreateBuffer(ctx, 1, 16, None, byref(err))
chk(err.value, "out")
chk(cl.clSetKernelArg(k, 0, 8, byref(c_void_p(bufs[0]))), "arg0")
chk(cl.clSetKernelArg(k, 1, 8, byref(c_void_p(outb))), "arg1")
chk(cl.clSetKernelArg(k, 2, 4, byref(c_uint32(N // 16))), "arg2")
gws = c_size_t(6 * 1024 * 256)
bw_ro = bench(lambda: chk(cl.clEnqueueNDRangeKernel(q, k, 1, None, byref(gws), None, 0, None, None), "nd"), N)
print(f"iGPU read-only stream 128 MiB: {bw_ro:.1f} GB/s")
