@echo off
setlocal
cd /d "%~dp0"
if "%CUDA_PATH_V12_9%"=="" set "CUDA_PATH_V12_9=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist ..\build\rtisa mkdir ..\build\rtisa
rem fbcu and the fbop ISA objects are built once ("rt\build.bat all" rebuilds them). fbcu gets --default-stream
rem per-thread, so each GPU lane thread's kernels go to that thread's own stream.
if "%1"=="all" del ..\build\fbcu_rt.obj ..\build\rtisa\*.obj 2>nul
call ..\tool\vcvars.bat 2022 || exit /b 1
rem CUDA 12.9 with the VS 2022 host compiler. GPU code for RTX 30 (sm_86, and its PTX for later GPUs), which RTX 40 runs
rem too (its own sm_89 code computed the same, no faster), and RTX 50 / RTX PRO Blackwell (sm_120a, with NVFP4 on the FP4
rem tensor cores)
set NV="%CUDA_PATH_V12_9%\bin\nvcc" -c -O3 -std=c++17 -lineinfo -gencode arch=compute_86,code=[sm_86,compute_86] -DFB_SM120A -gencode arch=compute_120a,code=sm_120a
if not exist ..\build\fbcu_rt.obj %NV% --default-stream per-thread -o ..\build\fbcu_rt.obj ..\cuda\fbcu.cu || exit /b 1
%NV% -o ..\build\ops.obj ops.cu || exit /b 1
%NV% -o ..\build\dsf.obj dsf.cu || exit /b 1
%NV% -o ..\build\ink.obj ink.cu || exit /b 1
%NV% -o ..\build\ink_vision.obj ink_vision.cu || exit /b 1
%NV% -o ..\build\dflash.obj dflash.cu || exit /b 1
%NV% -o ..\build\glm.obj glm.cu || exit /b 1
%NV% -o ..\build\glm_vision.obj glm_vision.cu || exit /b 1
%NV% -o ..\build\flux.obj flux.cu || exit /b 1
%NV% -o ..\build\m5n.obj m5n.cu || exit /b 1
%NV% -o ..\build\m5n_vision.obj m5n_vision.cu || exit /b 1
set CF=/nologo /O2 /Oi /GS- /std:c++20 /EHsc /Z7 /W3 /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS
rem fbop kernels, one TU per ISA with its own /arch (as in ..\src\build.bat), rebuilt when anything in ..\src is newer
set STALE=1
if exist ..\build\rtisa\amx.obj powershell -NoProfile -Command "if ((Get-ChildItem ..\src -Recurse -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1).LastWriteTime -gt (Get-Item ..\build\rtisa\amx.obj).LastWriteTime) { exit 1 }" && set STALE=0
if "%STALE%"=="0" goto host
cl %CF% /c /MP /Fo..\build\rtisa\ ..\src\isa\scalar.cpp ..\src\isa\sse42.cpp || exit /b 1
cl %CF% /c /MP /arch:AVX2 /Fo..\build\rtisa\ ..\src\isa\avx2.cpp ..\src\isa\avxvnni.cpp || exit /b 1
cl %CF% /c /MP /arch:AVX512 /Fo..\build\rtisa\ ..\src\isa\avx512.cpp ..\src\isa\avx512vnni.cpp ..\src\isa\amx.cpp || exit /b 1
:host
cl %CF% /arch:AVX2 /fp:fast /Fo..\build\ ref.cpp /Fe:fbref.exe || exit /b 1
rem the CPU glue kernels (rt/glue.h), baseline and AVX2
cl %CF% /c /Fo..\build\glue_base.obj glue.cpp || exit /b 1
cl %CF% /c /arch:AVX2 /Fo..\build\glue_avx2.obj glue.cpp || exit /b 1
rem main.obj first: shared COMDATs (CRT/std) resolve to the baseline copies, not an /arch TU's
cl %CF% /bigobj /I"%CUDA_PATH_V12_9%\include" /Fo..\build\ main.cpp /Fe:flashbang.exe /link ..\build\rtisa\scalar.obj ..\build\rtisa\sse42.obj ^
    ..\build\rtisa\avx2.obj ..\build\rtisa\avxvnni.obj ..\build\rtisa\avx512.obj ..\build\rtisa\avx512vnni.obj ^
    ..\build\rtisa\amx.obj ..\build\glue_base.obj ..\build\glue_avx2.obj ..\build\fbcu_rt.obj ..\build\ops.obj ..\build\dsf.obj ..\build\ink.obj ..\build\ink_vision.obj ..\build\dflash.obj ..\build\glm.obj ..\build\glm_vision.obj ..\build\flux.obj ..\build\m5n.obj ..\build\m5n_vision.obj "/LIBPATH:%CUDA_PATH_V12_9%\lib\x64" cudart.lib || exit /b 1
rem the shared CUDA runtime
if not exist cudart64_12.dll copy "%CUDA_PATH_V12_9%\bin\cudart64_12.dll" . >nul
echo built fbref.exe flashbang.exe
