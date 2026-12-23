@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >nul
cd /d C:\Users\videl\Desktop\artlite
cl /nologo /std:c++latest /Zc:__cplusplus /utf-8 /EHsc /MD /I C:\Xilinx\XRT\include test_xrt.cpp /Fe:test_xrt.exe /link C:\Xilinx\XRT\lib\xrt_coreutil.lib
echo BUILD=%ERRORLEVEL%
