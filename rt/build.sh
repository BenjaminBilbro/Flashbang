#!/bin/sh
# Linux build of flashbang (runtime) and fbref: nvcc for fbcu + rt/ops.cu + rt/dsf.cu + rt/ink.cu + rt/ink_vision.cu + rt/dflash.cu + rt/glm.cu + rt/glm_vision.cu + rt/flux.cu + rt/m5n.cu + rt/m5n_vision.cu, g++ for the host and the fbop ISA TUs.
# The host TU is baseline x86-64 (runs on SSE4.2-only CPUs); the fbop kernels pick the best ISA at run time.
set -e
ALL=$1
cd "$(dirname "$0")"
mkdir -p ../build/rt
CUDA=${CUDA:-/usr/local/cuda}
# ARCH: targets besides sm_86; unset, an sm_120 GPU's own code, with NVFP4 on its FP4 tensor cores (nvcc 12.9 and up)
if [ -z "${ARCH+x}" ] && nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | grep -q '^12\.0' &&
        $CUDA/bin/nvcc --help | grep -q sm_120a; then
    ARCH="-DFB_SM120A -gencode arch=compute_120a,code=sm_120a"
fi
NV="$CUDA/bin/nvcc -c -O3 -std=c++17 -lineinfo -gencode arch=compute_86,code=[sm_86,compute_86] ${ARCH:-}"
[ -f ../build/rt/fbcu_rt.o ] && [ "$ALL" != all ] || $NV --default-stream per-thread -o ../build/rt/fbcu_rt.o ../cuda/fbcu.cu &
$NV -o ../build/rt/ops.o ops.cu &
$NV -o ../build/rt/dsf.o dsf.cu &
$NV -o ../build/rt/ink.o ink.cu &
$NV -o ../build/rt/ink_vision.o ink_vision.cu &
$NV -o ../build/rt/dflash.o dflash.cu &
$NV -o ../build/rt/glm.o glm.cu &
$NV -o ../build/rt/glm_vision.o glm_vision.cu &
$NV -o ../build/rt/flux.o flux.cu &
$NV -o ../build/rt/m5n.o m5n.cu &
$NV -o ../build/rt/m5n_vision.o m5n_vision.cu &
CF="-c -O3 -g -std=c++20 -DNDEBUG"
A2="-mavx2 -mfma -mf16c -mbmi -mbmi2 -mlzcnt -mpopcnt"
A5="$A2 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavx512cd"
for t in "scalar" "sse42 -msse4.2 -mpopcnt" "avx2 $A2" "avxvnni $A2 -mavxvnni" \
         "avx512 $A5" "avx512vnni $A5 -mavx512vnni -mavx512bf16" \
         "amx $A5 -mavx512vnni -mavx512bf16 -mamx-tile -mamx-int8 -mamx-bf16"; do
    set -- $t; f=$1; shift
    [ -f ../build/rt/$f.o ] && [ "$ALL" != all ] && [ -z "$(find ../src -newer ../build/rt/$f.o -print -quit)" ] || ${CXX:-g++} $CF "$@" ../src/isa/$f.cpp -o ../build/rt/$f.o &
done
${CXX:-g++} $CF -I$CUDA/include main.cpp -o ../build/rt/main.o &
${CXX:-g++} $CF glue.cpp -o ../build/rt/glue_base.o &
${CXX:-g++} $CF $A2 glue.cpp -o ../build/rt/glue_avx2.o &
wait
${CXX:-g++} -o flashbang ../build/rt/main.o ../build/rt/scalar.o ../build/rt/sse42.o ../build/rt/avx2.o \
    ../build/rt/avxvnni.o ../build/rt/avx512.o ../build/rt/avx512vnni.o ../build/rt/amx.o \
    ../build/rt/glue_base.o ../build/rt/glue_avx2.o \
    ../build/rt/fbcu_rt.o ../build/rt/ops.o ../build/rt/dsf.o ../build/rt/ink.o ../build/rt/ink_vision.o ../build/rt/dflash.o ../build/rt/glm.o ../build/rt/glm_vision.o ../build/rt/flux.o ../build/rt/m5n.o ../build/rt/m5n_vision.o -L$CUDA/lib64 -lcudart -lpthread -ldl
${CXX:-g++} -O3 -std=c++20 -DNDEBUG -mavx2 -mfma -mf16c -o fbref ref.cpp -lpthread || echo "fbref skipped (needs AVX2 to run anyway)"
echo built flashbang
