@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >/dev/null
set XILINX_XRT=C:\Xilinx\XRT
cd /d C:\Users\videl\Desktop\artlite
uv pip install --no-build-isolation --no-deps -ve . -C cmake.build-type=Release
echo REBUILD_EXIT=%ERRORLEVEL%
