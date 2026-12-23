import ctypes, artlite._native as al
print("creating device", flush=True)
d = al.Device()
print("device created", flush=True)
k = ctypes.windll.kernel32
h = k.GetModuleHandleW("xrt_coreutil.dll")
buf = ctypes.create_unicode_buffer(1024)
if h:
    k.GetModuleFileNameW(h, buf, 1024)
    print("xrt_coreutil from:", buf.value)
else:
    print("xrt_coreutil not loaded yet")
import os
print("PATH has conda:", [p for p in os.environ.get("PATH","").split(";") if "conda" in p.lower()][:3])
