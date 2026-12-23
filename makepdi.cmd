@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Insiders\Common7\Tools\VsDevCmd.bat" -arch=amd64 >/dev/null
cd /d C:\Users\videl\Desktop\artlite
cl /nologo /std:c++latest /Zc:__cplusplus /utf-8 /EHsc /MD /DDISABLE_ABI_CHECK=1 /I csrc /I C:\Xilinx\XRT\include test_pdi.cpp csrc\shim_xrt\xclbin.cpp /Fe:test_pdi.exe /link C:\Xilinx\XRT\lib\xrt_coreutil.lib
echo BUILD=%ERRORLEVEL%
