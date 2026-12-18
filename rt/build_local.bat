@echo off
setlocal
cd /d "%~dp0"
if "%CUDA_PATH%"=="" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
if not exist ..\build\rtisa mkdir ..\build\rtisa
if "%1"=="all" del ..\build\fbcu_rt.obj ..\build\rtisa\*.obj 2>nul
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set NV="%CUDA_PATH%\bin\nvcc" -c -O3 -std=c++17 -lineinfo -allow-unsupported-compiler -gencode arch=compute_89,code=sm_89
if not exist ..\build\fbcu_rt.obj %NV% --default-stream per-thread -o ..\build\fbcu_rt.obj ..\cuda\fbcu.cu || exit /b 1
if not exist ..\build\ops.obj %NV% -o ..\build\ops.obj ops.cu || exit /b 1
if not exist ..\build\dsf.obj %NV% -o ..\build\dsf.obj dsf.cu || exit /b 1
if not exist ..\build\ink.obj %NV% -o ..\build\ink.obj ink.cu || exit /b 1
if not exist ..\build\ink_vision.obj %NV% -o ..\build\ink_vision.obj ink_vision.cu || exit /b 1
if not exist ..\build\dflash.obj %NV% -o ..\build\dflash.obj dflash.cu || exit /b 1
if not exist ..\build\glm.obj %NV% -o ..\build\glm.obj glm.cu || exit /b 1
if not exist ..\build\glm_vision.obj %NV% -o ..\build\glm_vision.obj glm_vision.cu || exit /b 1
if not exist ..\build\flux.obj %NV% -o ..\build\flux.obj flux.cu || exit /b 1
%NV% -o ..\build\m5n.obj m5n.cu || exit /b 1
if not exist ..\build\m5n_vision.obj %NV% -o ..\build\m5n_vision.obj m5n_vision.cu || exit /b 1
set CF=/nologo /O2 /Oi /GS- /std:c++20 /EHsc /Z7 /W3 /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS
set STALE=1
if exist ..\build\rtisa\amx.obj powershell -NoProfile -Command "if ((Get-ChildItem ..\src -Recurse -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime -gt (Get-Item ..\build\rtisa\amx.obj).LastWriteTime) { exit 1 }" && set STALE=0
if "%STALE%"=="0" goto host
cl %CF% /c /MP /Fo..\build\rtisa\ ..\src\isa\scalar.cpp ..\src\isa\sse42.cpp || exit /b 1
cl %CF% /c /MP /arch:AVX2 /Fo..\build\rtisa\ ..\src\isa\avx2.cpp ..\src\isa\avxvnni.cpp || exit /b 1
cl %CF% /c /MP /arch:AVX512 /Fo..\build\rtisa\ ..\src\isa\avx512.cpp ..\src\isa\avx512vnni.cpp ..\src\isa\amx.cpp || exit /b 1
:host
cl %CF% /c /Fo..\build\glue_base.obj glue.cpp || exit /b 1
cl %CF% /c /arch:AVX2 /Fo..\build\glue_avx2.obj glue.cpp || exit /b 1
cl %CF% /bigobj /I"%CUDA_PATH%\include" /Fo..\build\ main.cpp /Fe:flashbang.exe /link ..\build\rtisa\scalar.obj ..\build\rtisa\sse42.obj ^
    ..\build\rtisa\avx2.obj ..\build\rtisa\avxvnni.obj ..\build\rtisa\avx512.obj ..\build\rtisa\avx512vnni.obj ^
    ..\build\rtisa\amx.obj ..\build\glue_base.obj ..\build\glue_avx2.obj ..\build\fbcu_rt.obj ..\build\ops.obj ..\build\dsf.obj ..\build\ink.obj ..\build\ink_vision.obj ..\build\dflash.obj ..\build\glm.obj ..\build\glm_vision.obj ..\build\flux.obj ..\build\m5n.obj ..\build\m5n_vision.obj "/LIBPATH:%CUDA_PATH%\lib\x64" cudart_static.lib || exit /b 1
echo built flashbang.exe
