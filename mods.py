import ctypes, artlite._native as al, os
psapi=ctypes.WinDLL('psapi')
k32=ctypes.WinDLL('kernel32', use_last_error=True)
k32.GetCurrentProcess.restype=ctypes.c_void_p
h=k32.GetCurrentProcess()
arr=(ctypes.c_void_p*2048)()
n=ctypes.c_ulong()
psapi.EnumProcessModules(ctypes.c_void_p(h), arr, ctypes.sizeof(arr), ctypes.byref(n))
for i in range(n.value//ctypes.sizeof(ctypes.c_void_p)):
    buf=ctypes.create_unicode_buffer(1024)
    psapi.GetModuleFileNameExW(ctypes.c_void_p(h), ctypes.c_void_p(arr[i]), buf, 1024)
    if 'xrt' in buf.value.lower() or 'amd' in buf.value.lower() or 'npu' in buf.value.lower():
        print(buf.value)
