#pragma once
// The machine's GPUs in nvidia-smi's order, read through NVML (the driver's library): CUDA's own list is fixed by the
// first CUDA call, which the choice of GPUs comes before
#include "../src/std.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

struct Gpu {
    size_t total = 0;       // VRAM
    int cc = 0;             // compute capability, 806 for 8.6
    bool display = false;   // a display is attached
    unsigned cores = 0;
};

// empty without NVML
inline vector<Gpu> list_gpus() {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvml.dll");
    auto sym = [&](const char* n) { return lib ? (void*)GetProcAddress(lib, n) : nullptr; };
#else
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    auto sym = [&](const char* n) { return lib ? dlsym(lib, n) : nullptr; };
#endif
    struct Memory {
        unsigned long long total, free, used;
    };
    auto init = (int (*)())sym("nvmlInit_v2");
    auto count = (int (*)(unsigned*))sym("nvmlDeviceGetCount_v2");
    auto handle = (int (*)(unsigned, void**))sym("nvmlDeviceGetHandleByIndex_v2");
    auto memory = (int (*)(void*, Memory*))sym("nvmlDeviceGetMemoryInfo");
    auto cc = (int (*)(void*, int*, int*))sym("nvmlDeviceGetCudaComputeCapability");
    auto display = (int (*)(void*, int*))sym("nvmlDeviceGetDisplayActive");
    auto cores = (int (*)(void*, unsigned*))sym("nvmlDeviceGetNumGpuCores");
    unsigned n = 0;
    if (!init || !count || !handle || !memory || !cc || !display || init() || count(&n))
        return {};

    vector<Gpu> r(n);
    for (unsigned i = 0; i < n; i++) {
        void* h = nullptr;
        Memory m = {};
        int major = 0, minor = 0, on = 0;
        if (handle(i, &h))
            continue;

        memory(h, &m);
        cc(h, &major, &minor);
        display(h, &on);
        r[i] = { (size_t)m.total, major * 100 + minor, on != 0 };
        if (cores)
            cores(h, &r[i].cores);
    }

    return r;
}
