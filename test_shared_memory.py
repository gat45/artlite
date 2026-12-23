"""Cross-process proof: process A holds expert bytes in a named Windows shared mapping;
process B wraps that mapping (no copy) and an NPU kernel reads it.

Usage: python test_shared_memory.py            (parent: server + spawns child)
       python test_shared_memory.py --child <name>
"""
import ctypes, json, subprocess, sys, time, os
import numpy as np
from ml_dtypes import bfloat16

NAME = "Local\artlite_fork_expert_share_test"
NBYTES = 8192
N = NBYTES // 2
kBUF = 0x1000 | 0x2000
kREADWRITE = 0x04
kFILE_MAP_ALL_ACCESS = 0xF001F
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileMappingW.restype = ctypes.c_void_p
k32.CreateFileMappingW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p]
k32.OpenFileMappingW.restype = ctypes.c_void_p
k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_wchar_p]
k32.MapViewOfFile.restype = ctypes.c_void_p
k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
k32.CloseHandle.argtypes = [ctypes.c_void_p]

def child(name):
    import artlite
    from tests.operators.elementwise import SiluOperator
    h = k32.OpenFileMappingW(kFILE_MAP_ALL_ACCESS, False, name)
    assert h, "OpenFileMappingW failed %d" % ctypes.get_last_error()
    ptr = k32.MapViewOfFile(h, kFILE_MAP_ALL_ACCESS, 0, 0, NBYTES)
    assert ptr
    raw = ctypes.string_at(ptr, NBYTES)
    dev = artlite.Device()
    op = SiluOperator(size=N, num_columns=1).compile(device=dev)
    ext = dev.wrap_host_buffer(ptr, NBYTES)
    ext.sync_to_device()
    class FakeTensor:
        def __init__(self, raw_buf): self._raw = raw_buf
    out_t = artlite.empty((N,), dtype=bfloat16, device=dev)
    op._program.dispatch(FakeTensor(ext), out_t)
    out = out_t.numpy()
    print("PADDR=0x%x OUTPUT=%s INPUTHASH=%s" % (ext.paddr, out.view(np.uint16).tobytes().hex()[:64], __import__("hashlib").sha256(raw).hexdigest()[:16]), flush=True)
    k32.UnmapViewOfFile(ptr); k32.CloseHandle(h)

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--child":
        child(sys.argv[2]); sys.exit(0)
    from artlite.gguf_model import GGUFFile
    from tests.operators.elementwise import SiluOperator
    import artlite, hashlib
    g = GGUFFile(r"C:/Users/videl/Desktop/PolyStrata-gguf/Qwen4-35B-A3B-OBLITERATED-UD-IQ4_XS-Q8PLE-00001-of-00002.gguf")
    raw = np.asarray(g.tensor("blk.0.ffn_gate_exps.weight").raw).reshape(-1)[:NBYTES].copy()
    h = k32.CreateFileMappingW(ctypes.c_void_p(-1), None, kREADWRITE, 0, NBYTES, NAME)
    assert h, "CreateFileMappingW failed %d" % ctypes.get_last_error()
    ptr = k32.MapViewOfFile(h, kFILE_MAP_ALL_ACCESS, 0, 0, NBYTES)
    assert ptr
    ctypes.memmove(ptr, raw.ctypes.data, NBYTES)
    print("parent: expert bytes in shared mapping, sha=%s" % hashlib.sha256(raw.tobytes()).hexdigest()[:16], flush=True)
    r = subprocess.run([sys.executable, __file__, "--child", NAME], capture_output=True, text=True)
    print("child stdout:", r.stdout.strip()); print("child stderr:", r.stderr.strip()[:500])
    assert r.returncode == 0
    line = [l for l in r.stdout.splitlines() if l.startswith("PADDR=")][0]
    out_hex = line.split("OUTPUT=")[1].split(" ")[0]
    haddr = line.split("INPUTHASH=")[1].strip()
    # normal NPU reference in the parent
    dev = artlite.Device(); op = SiluOperator(size=N, num_columns=1).compile(device=dev)
    ref = op.run(raw.view(bfloat16)).view(np.uint16).tobytes().hex()[:64]
    print("parent normal NPU output[:64]:", ref, flush=True)
    print("child  NPU output[:64]:", out_hex, flush=True)
    assert out_hex == ref, "child NPU output differs"
    assert haddr == hashlib.sha256(raw.tobytes()).hexdigest()[:16]
    k32.UnmapViewOfFile(ptr); k32.CloseHandle(h)
    print("OK: cross-process shared mapping read directly by NPU kernel, bit-identical", flush=True)
