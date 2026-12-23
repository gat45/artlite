"""Same RAM buffer seen by Vulkan (Radeon 880M iGPU driver) and by the NPU (XRT/Artlite).

A Vulkan host-visible buffer is allocated on GPU0 (AMD Radeon 880M), mapped, filled with bytes of a
Qwen4 GGUF expert tensor, then wrapped by Artlite Device.wrap_host_buffer (no copy) and read by an
NPU kernel (SiluOperator). Output must equal the normal Artlite buffer path bit for bit.
"""
import ctypes
from ctypes import c_uint32, c_uint64, c_int32, c_void_p, c_float, c_size_t, POINTER, Structure, byref

import numpy as np
from ml_dtypes import bfloat16

import artlite
from tests.operators.elementwise import SiluOperator
from artlite.gguf_model import GGUFFile

PATH = r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf"
NBYTES = 8192
N = NBYTES // 2

class VkApplicationInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("pApplicationName", ctypes.c_char_p),
                ("applicationVersion", c_uint32), ("pEngineName", ctypes.c_char_p), ("engineVersion", c_uint32),
                ("apiVersion", c_uint32)]

class VkInstanceCreateInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
                ("pApplicationInfo", POINTER(VkApplicationInfo)), ("enabledLayerCount", c_uint32),
                ("ppEnabledLayerNames", c_void_p), ("enabledExtensionCount", c_uint32),
                ("ppEnabledExtensionNames", c_void_p)]

class VkDeviceQueueCreateInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
                ("queueFamilyIndex", c_uint32), ("queueCount", c_uint32), ("pQueuePriorities", POINTER(c_float))]

class VkDeviceCreateInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
                ("queueCreateInfoCount", c_uint32), ("pQueueCreateInfos", POINTER(VkDeviceQueueCreateInfo)),
                ("enabledLayerCount", c_uint32), ("ppEnabledLayerNames", c_void_p),
                ("enabledExtensionCount", c_uint32), ("ppEnabledExtensionNames", c_void_p),
                ("pEnabledFeatures", c_void_p)]

class VkBufferCreateInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("size", c_uint64),
                ("usage", c_uint32), ("sharingMode", c_uint32), ("queueFamilyIndexCount", c_uint32),
                ("pQueueFamilyIndices", POINTER(c_uint32))]

class VkMemoryRequirements(Structure):
    _fields_ = [("size", c_uint64), ("alignment", c_uint64), ("memoryTypeBits", c_uint32)]

class VkMemoryAllocateInfo(Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("allocationSize", c_uint64),
                ("memoryTypeIndex", c_uint32)]

vk = ctypes.WinDLL("vulkan-1.dll")
vk.vkCreateInstance.argtypes = [POINTER(VkInstanceCreateInfo), c_void_p, POINTER(c_void_p)]
vk.vkCreateInstance.restype = c_int32
vk.vkEnumeratePhysicalDevices.argtypes = [c_void_p, POINTER(c_uint32), POINTER(c_void_p)]
vk.vkEnumeratePhysicalDevices.restype = c_int32
vk.vkGetPhysicalDeviceProperties.argtypes = [c_void_p, c_void_p]
vk.vkGetPhysicalDeviceQueueFamilyProperties.argtypes = [c_void_p, POINTER(c_uint32), c_void_p]
vk.vkGetPhysicalDeviceMemoryProperties.argtypes = [c_void_p, c_void_p]
vk.vkCreateDevice.argtypes = [c_void_p, POINTER(VkDeviceCreateInfo), c_void_p, POINTER(c_void_p)]
vk.vkCreateDevice.restype = c_int32
vk.vkDestroyDevice.argtypes = [c_void_p, c_void_p]
vk.vkDestroyInstance.argtypes = [c_void_p, c_void_p]
vk.vkCreateBuffer.argtypes = [c_void_p, POINTER(VkBufferCreateInfo), c_void_p, POINTER(c_void_p)]
vk.vkCreateBuffer.restype = c_int32
vk.vkGetBufferMemoryRequirements.argtypes = [c_void_p, c_void_p, POINTER(VkMemoryRequirements)]
vk.vkAllocateMemory.argtypes = [c_void_p, POINTER(VkMemoryAllocateInfo), c_void_p, POINTER(c_void_p)]
vk.vkAllocateMemory.restype = c_int32
vk.vkBindBufferMemory.argtypes = [c_void_p, c_void_p, c_void_p, c_uint64]
vk.vkBindBufferMemory.restype = c_int32
vk.vkMapMemory.argtypes = [c_void_p, c_void_p, c_uint64, c_uint64, c_uint32, POINTER(c_void_p)]
vk.vkMapMemory.restype = c_int32
vk.vkUnmapMemory.argtypes = [c_void_p, c_void_p]
vk.vkDestroyBuffer.argtypes = [c_void_p, c_void_p, c_void_p]

# --- Vulkan instance ---
app = VkApplicationInfo(sType=0, pNext=None, pApplicationName=b"artlite-fork", applicationVersion=1,
                        pEngineName=b"artlite-fork", engineVersion=1, apiVersion=(1 << 22) | (1 << 12))
ci = VkInstanceCreateInfo(sType=1, pNext=None, flags=0, pApplicationInfo=ctypes.pointer(app), enabledLayerCount=0,
                          ppEnabledLayerNames=None, enabledExtensionCount=0, ppEnabledExtensionNames=None)
inst = c_void_p()
rc = vk.vkCreateInstance(byref(ci), None, byref(inst))
assert rc == 0, rc
n = c_uint32(0)
assert vk.vkEnumeratePhysicalDevices(inst, byref(n), None) == 0
gpus = (c_void_p * n.value)()
assert vk.vkEnumeratePhysicalDevices(inst, byref(n), gpus) == 0
props = (ctypes.c_ubyte * 1024)()
phys = None
for i in range(n.value):
    vk.vkGetPhysicalDeviceProperties(gpus[i], byref(props))
    vid = ctypes.c_uint32.from_buffer(props, 8).value
    name = bytes(props[20:276]).split(b"\0")[0].decode("utf-8", "replace")
    print("Vulkan GPU%d: %s" % (i, name), flush=True)
    if vid == 0x1002 and "880M" in name:
        phys = gpus[i]
assert phys is not None, "Radeon 880M not found"

# queue family (compute)
nq = c_uint32(0)
vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, byref(nq), None)
qprops = (ctypes.c_ubyte * (24 * nq.value))()
vk.vkGetPhysicalDeviceQueueFamilyProperties(phys, byref(nq), byref(qprops))
qf = None
for i in range(nq.value):
    flags = ctypes.c_uint32.from_buffer(qprops, 24 * i).value
    if flags & 0x2:  # VK_QUEUE_COMPUTE_BIT
        qf = i
        break
assert qf is not None, "no compute queue family"
prio = (c_float * 1)(1.0)
qci = VkDeviceQueueCreateInfo(sType=2, pNext=None, flags=0, queueFamilyIndex=qf, queueCount=1,
                              pQueuePriorities=prio)
dci = VkDeviceCreateInfo(sType=3, pNext=None, flags=0, queueCreateInfoCount=1, pQueueCreateInfos=ctypes.pointer(qci),
                         enabledLayerCount=0, ppEnabledLayerNames=None, enabledExtensionCount=0,
                         ppEnabledExtensionNames=None, pEnabledFeatures=None)
dev_vk = c_void_p()
rc = vk.vkCreateDevice(phys, byref(dci), None, byref(dev_vk))
assert rc == 0, rc
print("Vulkan device created on Radeon 880M, compute queue family", qf, flush=True)

# --- host-visible buffer ---
bci = VkBufferCreateInfo(sType=12, pNext=None, flags=0, size=NBYTES, usage=0x20, sharingMode=0,
                         queueFamilyIndexCount=0, pQueueFamilyIndices=None)  # STORAGE_BUFFER
buf = c_void_p()
rc = vk.vkCreateBuffer(dev_vk, byref(bci), None, byref(buf))
assert rc == 0, rc
req = VkMemoryRequirements()
vk.vkGetBufferMemoryRequirements(dev_vk, buf, byref(req))
mprops = (ctypes.c_ubyte * 2048)()
vk.vkGetPhysicalDeviceMemoryProperties(phys, byref(mprops))
ntypes = ctypes.c_uint32.from_buffer(mprops, 0).value
mtype = None
for i in range(ntypes):
    flags = ctypes.c_uint32.from_buffer(mprops, 4 + 8 * i).value
    if (req.memoryTypeBits & (1 << i)) and (flags & 0x2):  # HOST_VISIBLE
        mtype = i
        if flags & 0x4:  # prefer HOST_COHERENT
            break
assert mtype is not None, "no host-visible Vulkan memory type"
ami = VkMemoryAllocateInfo(sType=5, pNext=None, allocationSize=req.size, memoryTypeIndex=mtype)
mem = c_void_p()
rc = vk.vkAllocateMemory(dev_vk, byref(ami), None, byref(mem))
assert rc == 0, rc
assert vk.vkBindBufferMemory(dev_vk, buf, mem, 0) == 0
ptr = c_void_p()
rc = vk.vkMapMemory(dev_vk, mem, 0, 0xFFFFFFFFFFFFFFFF, 0, byref(ptr))
assert rc == 0, rc
print("Vulkan host-visible buffer: req.size=%d memoryType=%d mapped ptr=0x%x page-aligned=%s" %
      (req.size, mtype, ptr.value or 0, (ptr.value % 4096 == 0)), flush=True)

# --- expert bytes -> Vulkan mapped memory ---
g = GGUFFile(PATH)
raw = np.asarray(g.tensor("blk.0.ffn_gate_exps.weight").raw).reshape(-1)[:NBYTES].copy()
ctypes.memmove(ptr, raw.ctypes.data, NBYTES)

# --- NPU normal reference ---
dev = artlite.Device()
op = SiluOperator(size=N, num_columns=1).compile(device=dev)
normal_out = op.run(raw.view(bfloat16)).copy()

# --- NPU reads the Vulkan buffer directly ---
ext = dev.wrap_host_buffer(ptr.value, NBYTES)
ext.sync_to_device()
print("wrapped Vulkan ptr in XRT/Artlite: paddr=0x%x" % ext.paddr, flush=True)

class FakeTensor:
    def __init__(self, raw_buf):
        self._raw = raw_buf

out_t = artlite.empty((N,), dtype=bfloat16, device=dev)
op._program.dispatch(FakeTensor(ext), out_t)
vk_out = out_t.numpy().copy()
same = np.array_equal(normal_out.view(np.uint16), vk_out.view(np.uint16))
print("NPU output from Vulkan buffer bit-identical to normal path:", same, flush=True)
assert same
assert ctypes.string_at(ptr.value, NBYTES) == raw.tobytes()
print("Vulkan buffer content unchanged after NPU read: True", flush=True)

vk.vkUnmapMemory(dev_vk, mem)
vk.vkDestroyBuffer(dev_vk, buf, None)
vk.vkDestroyDevice(dev_vk, None)
vk.vkDestroyInstance(inst, None)
print("OK: same Vulkan/RAM buffer read directly by the NPU kernel (no copy)", flush=True)
