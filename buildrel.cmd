@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul
set XILINX_XRT=C:\Xilinx\XRT
cd /d C:\Users\videl\Desktop\artlite-fork
cmake -B build -DCMAKE_BUILD_TYPE=Release
if errorlevel 1 exit /b 1
cmake --build build --parallel
if errorlevel 1 exit /b 1
copy /y build\_native.pyd .venv\Lib\site-packages\artlite\_native.pyd
echo BUILD_EXIT=%ERRORLEVEL%
