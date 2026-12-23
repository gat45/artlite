import ctypes, struct, sys
from ctypes import wintypes
# 1) NPU via XRT / Artlite
from artlite import _native as al
dev = al.Device()
d = sys.argv[1]
exe = al.Executable.from_files(d + r"\main.pdi", d + r"\insts.bin")
ctx = dev.create_context(exe)
print("NPU: XRT device + hw_context OK", flush=True)
# 2) iGPU via Vulkan in the same process
vk = ctypes.WinDLL("vulkan-1.dll")
vk.vkCreateInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
vk.vkCreateInstance.restype = ctypes.c_int32
ci = (ctypes.c_ubyte * 64)()
struct.pack_into("<I", ci, 0, 1)  # sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO
inst = ctypes.c_void_p()
rc = vk.vkCreateInstance(ctypes.byref(ci), None, ctypes.byref(inst))
print("Vulkan: vkCreateInstance rc=%d" % rc, flush=True)
assert rc == 0
vk.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
vk.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
n = ctypes.c_uint32(0)
assert vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), None) == 0 and n.value > 0
arr = (ctypes.c_void_p * n.value)()
assert vk.vkEnumeratePhysicalDevices(inst, ctypes.byref(n), arr) == 0
vk.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
props = (ctypes.c_ubyte * 1024)()
igpu_seen = False
for i in range(n.value):
    vk.vkGetPhysicalDeviceProperties(arr[i], ctypes.byref(props))
    api, drv, vid, did, dtype = struct.unpack_from("<IIIII", props, 0)
    name = bytes(props[20:276]).split(b"\0")[0].decode("utf-8", "replace")
    print("Vulkan GPU%d: %s (vendor=0x%04x, type=%d)" % (i, name, vid, dtype), flush=True)
    if vid == 0x1002 and "880M" in name:
        igpu_seen = True
assert igpu_seen, "Radeon 880M not found via Vulkan"
print("BOTH DRIVERS OK in one process: XRT NPU context + Vulkan Radeon 880M", flush=True)
