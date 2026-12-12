#pragma once
#include "../src/std.h"
#include <atomic>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ipc {
constexpr uint64_t magic = 0x314d48534246ull;
constexpr size_t commands = 4096, command_bytes = 64u << 20;
constexpr size_t replies = commands + command_bytes, reply_bytes = 8u << 20;
constexpr uint32_t version = 2;   // of the layout (the front end writes it, the engine checks it)
constexpr size_t states = replies + reply_bytes, state_bytes = 256u << 10, state_slots = 16;   // a ring per state kind
constexpr size_t journal = states + 4 * state_slots * state_bytes, journal_bytes = 64u << 10, journal_count = 256;
constexpr size_t bytes = journal + journal_count * journal_bytes;
constexpr size_t ready = 16, fault = 24, watch = 32, published = 40, dropped = 48;
constexpr size_t command_write = 64, command_read = 128, reply_write = 192, reply_read = 256;
constexpr size_t latest = 320;
static_assert(atomic<uint64_t>::is_always_lock_free);

struct Shared {
    char* data = nullptr;
    uint64_t serial[4]{}, sequence = 0;
#ifdef _WIN32
    HANDLE mapping = nullptr, command_event = nullptr, reply_event = nullptr;
#else
    int fd = -1;
#endif

    std::atomic_ref<uint64_t> word(size_t at) { return std::atomic_ref<uint64_t>(*(uint64_t*)(data + at)); }

    bool open(const string& name) {
#ifdef _WIN32
        mapping = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, name.c_str());
        if (!mapping)
            return false;

        data = (char*)MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, bytes);
        command_event = OpenEventA(SYNCHRONIZE, FALSE, (name + ".commands").c_str());
        reply_event = OpenEventA(EVENT_MODIFY_STATE, FALSE, (name + ".replies").c_str());
        if (!command_event || !reply_event)
            return false;
#else
        fd = shm_open(name.c_str(), O_RDWR, 0600);
        if (fd < 0)
            return false;

        struct stat st {};
        if (fstat(fd, &st) || st.st_size != (off_t)bytes)
            return false;

        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p != MAP_FAILED)
            data = (char*)p;
#endif
        return data && word(0).load(std::memory_order_acquire) == magic && *(uint32_t*)(data + 8) == version && *(uint32_t*)(data + 12) == bytes;
    }

    ~Shared() {
        if (data)
            word(ready).store(0, std::memory_order_release);
#ifdef _WIN32
        if (data)
            UnmapViewOfFile(data);
        for (HANDLE h : { mapping, command_event, reply_event })
            if (h)
                CloseHandle(h);
#else
        if (data)
            munmap(data, bytes);
        if (fd >= 0)
            close(fd);
#endif
    }

    void wait() {
#ifdef _WIN32
        WaitForSingleObject(command_event, 10);
#else
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif
    }

    bool receive(uint16_t& type, string& body) {
        const uint64_t r = word(command_read).load(std::memory_order_relaxed);
        const uint64_t w = word(command_write).load(std::memory_order_acquire);
        if (w == r)
            return false;

        auto copy = [&](void* dst, size_t at, size_t n) {
            at %= command_bytes;
            size_t first = std::min(n, command_bytes - at);
            memcpy(dst, data + commands + at, first);
            if (first < n)
                memcpy((char*)dst + first, data + commands, n - first);
        };

        uint32_t header[2];
        copy(header, r, 8);
        const size_t n = header[0], used = (n + 15) & ~size_t(7);
        if (w - r > command_bytes || used > w - r || used > command_bytes) {
            word(fault).store(1, std::memory_order_release);
            return false;
        }

        type = (uint16_t)header[1];
        body.resize(n);
        copy(body.data(), r + 8, n);
        word(command_read).store(r + used, std::memory_order_release);
        return true;
    }

    size_t reply_room() {
        return reply_bytes - (word(reply_write).load(std::memory_order_relaxed) - word(reply_read).load(std::memory_order_acquire));
    }

    bool reply(uint16_t type, const void* p, size_t n) {
        const uint64_t w = word(reply_write).load(std::memory_order_relaxed);
        const uint64_t r = word(reply_read).load(std::memory_order_acquire);
        const size_t used = (n + 23) & ~size_t(7);
        if (used > reply_bytes || w - r > reply_bytes - used) {
            // A stopped host cannot hold the conductor. Fail the session explicitly, never lose a token silently.
            word(fault).store(2, std::memory_order_release);
            return false;
        }

        auto copy = [&](size_t at, const void* src, size_t count) {
            at %= reply_bytes;
            size_t first = std::min(count, reply_bytes - at);
            memcpy(data + replies + at, src, first);
            if (first < count)
                memcpy(data + replies, (const char*)src + first, count - first);
        };

        uint32_t header[] = { (uint32_t)n, type };
        copy(w, header, 8);
        copy(w + 8, &sequence, 8);
        copy(w + 16, p, n);
        word(reply_write).store(w + used, std::memory_order_release);
#ifdef _WIN32
        SetEvent(reply_event);
#endif
        return true;
    }

    bool write_slot(size_t at, uint64_t version, uint16_t type, const void* p, size_t n) {
        auto guard = word(at);
        uint64_t old = guard.load(std::memory_order_relaxed);
        if ((old & 3) || !guard.compare_exchange_strong(old, version | 1, std::memory_order_acquire))
            return false;

        *(uint32_t*)(data + at + 8) = (uint32_t)n;
        *(uint32_t*)(data + at + 12) = type;
        if (n)
            memcpy(data + at + 64, p, n);
        guard.store(version, std::memory_order_release);
        return true;
    }

    // A state record (hello, stats, mem, config) into its kind's ring of state_slots: the reader takes every one it has
    // not seen, oldest first, so a late reader catches up. The writer never waits: a record whose slot the reader is
    // copying (state_slots records behind) is dropped, and counted.
    void snapshot(int kind, uint16_t type, const void* p, size_t n) {
        if (n > state_bytes - 64) {
            word(fault).store(3, std::memory_order_release);
            return;
        }

        const uint64_t seq = ++serial[kind];
        if (!write_slot(states + (kind * state_slots + (seq - 1) % state_slots) * state_bytes, seq << 2, type, p, n))
            word(dropped).fetch_add(1, std::memory_order_relaxed);
        word(latest + kind * 64).store(seq, std::memory_order_release);
    }

    void append(uint16_t type, const void* p, size_t n) {
        if (n > journal_bytes - 64) {
            word(dropped).fetch_add(1, std::memory_order_relaxed);
            return;
        }

        uint64_t seq = ++sequence;
        if (!write_slot(journal + ((seq - 1) % journal_count) * journal_bytes, seq << 2, type, p, n))
            word(dropped).fetch_add(1, std::memory_order_relaxed);
        word(published).store(seq, std::memory_order_release);
    }

    void send(uint16_t type, const void* p, size_t n) {
        if (type == 1 || type == 3 || type == 4 || type == 7) {
            int k = type == 1 ? 0 : type == 3 ? 1 : type == 4 ? 2 : 3;
            snapshot(k, type, p, n);
        } else if (type == 2 && n > journal_bytes - 64) {
            const size_t chunk = (journal_bytes - 72) / 32 * 32;
            string part(8 + chunk, '\0');
            memcpy(part.data(), p, 8);
            for (size_t at = 8; at < n; at += chunk) {
                size_t take = std::min(chunk, n - at);
                memcpy(part.data() + 8, (const char*)p + at, take);
                append(type, part.data(), 8 + take);
            }
        } else if (type == 2 || type == 5)
            append(type, p, n);
        else
            reply(type, p, n);
    }
};
}
