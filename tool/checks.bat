@echo off
rem Builds and runs the unit checks (after rt\build.bat, which builds the objects they link). No model or GPU state
rem is changed; the CUDA checks need a free GPU. Executables go to build\checks. Also needs node, and python with the
rem packages tool\model_zip.py uses (README.md, Models).
setlocal
cd /d "%~dp0.."
if "%CUDA_PATH_V12_9%"=="" set "CUDA_PATH_V12_9=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "CUDA=%CUDA_PATH_V12_9%"
set OUT=build\checks
if not exist %OUT% mkdir %OUT%
if not exist %OUT%\cudart64_12.dll copy "%CUDA%\bin\cudart64_12.dll" %OUT% >nul

call tool\vcvars.bat 2022 || exit /b 1

rem CUDA checks: nvcc 12.9, the engine's GPU targets
set NV="%CUDA%\bin\nvcc" -O3 -std=c++17 -gencode arch=compute_86,code=[sm_86,compute_86] -DFB_SM120A -gencode arch=compute_120a,code=sm_120a
%NV% tool\check_context.cu build\ops.obj -o %OUT%\check_context.exe || exit /b 1
%NV% tool\check_graphs.cu -o %OUT%\check_graphs.exe || exit /b 1
%NV% tool\check_fusion.cu build\ops.obj build\fbcu_rt.obj -o %OUT%\check_fusion.exe || exit /b 1
%NV% tool\check_m5n.cu build\m5n.obj -o %OUT%\check_m5n.exe || exit /b 1

rem host checks
set CF=/nologo /O2 /std:c++20 /EHsc /MT /DNDEBUG /D_CRT_SECURE_NO_WARNINGS /I"%CUDA%\include" /Fo%OUT%\
set CUDART=/LIBPATH:"%CUDA%\lib\x64" cudart.lib
set ISA=build\rtisa\scalar.obj build\rtisa\sse42.obj build\rtisa\avx2.obj build\rtisa\avxvnni.obj build\rtisa\avx512.obj build\rtisa\avx512vnni.obj build\rtisa\amx.obj
cl %CF% /UNDEBUG tool\check_experts.cpp /Fe:%OUT%\check_experts.exe /link %CUDART% || exit /b 1
cl %CF% tool\check_sampling.cpp build\glue_base.obj /Fe:%OUT%\check_sampling.exe /link %CUDART% || exit /b 1
cl %CF% /UNDEBUG tool\check_expert_schedule.cpp /Fe:%OUT%\check_expert_schedule.exe /link build\glue_base.obj build\ops.obj build\fbcu_rt.obj %CUDART% || exit /b 1
cl %CF% tool\check_memory.cpp /Fe:%OUT%\check_memory.exe /link %CUDART% || exit /b 1
cl %CF% tool\check_model.cpp /Fe:%OUT%\check_model.exe || exit /b 1
cl %CF% tool\check_cpugemm.cpp %ISA% build\glue_base.obj build\glue_avx2.obj /Fe:%OUT%\check_cpugemm.exe /link dbghelp.lib || exit /b 1
cl %CF% tool\check_ipc.cpp /Fe:build\check_ipc.exe || exit /b 1

%OUT%\check_sampling.exe || exit /b 1
%OUT%\check_experts.exe || exit /b 1
%OUT%\check_expert_schedule.exe || exit /b 1
if not exist %OUT%\memory mkdir %OUT%\memory
%OUT%\check_memory.exe %OUT%\memory || exit /b 1
call python tool\check_model.py %OUT%\check_model.exe || exit /b 1
%OUT%\check_cpugemm.exe > %OUT%\cpugemm.csv || exit /b 1
%OUT%\check_context.exe || exit /b 1
%OUT%\check_graphs.exe || exit /b 1
%OUT%\check_fusion.exe || exit /b 1
%OUT%\check_m5n.exe || exit /b 1
node tool\check_terminal.mjs || exit /b 1
node tool\check_memory_ui.mjs || exit /b 1
node tool\check_markdown.mjs || exit /b 1
echo all checks passed
