@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul
set XILINX_XRT=C:\Xilinx\XRT
cd /d C:\Users\videl\Desktop\artlite
uv venv
uv sync --no-dev
set RC=%ERRORLEVEL%
echo SYNC_EXIT=%RC%
exit /b %RC%
