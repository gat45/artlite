@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul
set XILINX_XRT=C:\Xilinx\XRT
cd /d C:\Users\videl\Desktop\artlite
uv pip install scikit-build-core nanobind==3.1.0
uv pip install --no-build-isolation --no-deps -ve .
echo REBUILD_EXIT=%ERRORLEVEL%
