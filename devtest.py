import sys, traceback
from artlite import _native as al

d = sys.argv[1]
dev = al.Device()
print("device ok", flush=True)
exe = al.Executable.from_files(d + r"\main.pdi", d + r"\insts.bin")
print("exe ok", flush=True)
try:
    ctx = dev.create_context(exe)
    print("ctx ok", ctx, flush=True)
except Exception as e:
    print("ERR", type(e).__name__, e, flush=True)
    traceback.print_exc()
