import pathlib

for p in [r".venv/Lib/site-packages/_editable_skbc_artlite.py", r".venv/Lib/site-packages/_editable_skbc_artlite.pth"]:
    f = pathlib.Path(p)
    s = f.read_text(encoding="utf-8")
    s2 = s.replace("Desktop" + chr(92) * 2 + "artlite" + chr(92) * 2,
                   "Desktop" + chr(92) * 2 + "artlite-fork" + chr(92) * 2)
    s2 = s2.replace("Desktop" + chr(92) + "artlite" + chr(92),
                    "Desktop" + chr(92) + "artlite-fork" + chr(92))
    f.write_text(s2, encoding="utf-8")
    print(p, s != s2)
