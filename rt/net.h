#pragma once
// The link to the front end: a shared-memory session (rt/shared.h) the front end creates and names with --ipc.
// Frames are u32 len | u16 type | u16 flags | payload. Without --ipc (test and bench modes) nothing is sent.
#include "../src/std.h"
#include "core.h"
#include "shared.h"
#include <algorithm>

// engine -> front end: hello, events, stats, mem, step, seq, config, tokens, heap, tensor, picture, loras
// front end -> engine: submit, cancel, set, heap, tensor, image, loras
// F_STEP: a step's segments at plan time; F_SEQ: a sequence admitted / reset / finished (JSON)
// F_CONFIG: the settings (rt/config.h JSON); F_SET: {"key": "value", ...}
enum Frame : uint16_t {
    F_HELLO = 1,
    F_EVENTS = 2,
    F_STATS = 3,
    F_MEM = 4,
    F_STEP = 5,
    F_SEQ = 6,
    F_CONFIG = 7,
    F_SUBMIT = 10,
    F_CANCEL = 11,
    F_TOKENS = 12,
    F_SET = 13,
    F_HEAP = 16,     // request -> categorized heap snapshot (JSON)
    F_TENSOR = 17,   // tensor name -> sampled distribution (JSON)
    F_IMAGE = 18,    // a request for an image (rt/imager.h)
    F_PICTURE = 19,  // how far it is, and its pictures
    F_LORAS = 24,    // the image model's LoRAs (rt/lora.h) -> their bytes, the room there is, why they are not in force (JSON)
};

inline string frame(uint16_t type, const void* p, size_t n) {
    heap::Scope scope(heap::Telemetry);
    string m(8 + n, '\0');
    uint32_t len = (uint32_t)n;
    memcpy(&m[0], &len, 4);
    memcpy(&m[4], &type, 2);
    if (n)
        memcpy(&m[8], p, n);
    return m;
}

struct Net {
    unique_ptr<ipc::Shared> shared;
    thread th;   // reads the front end's frames
    atomic<bool> connected{ false };
    atomic<bool> events{ false };              // the front end wants telemetry spans
    atomic<uint64_t> client{ 1 };              // bumped when the front end goes away
    function<string()> hello;                  // the first frames for the front end
    function<void(uint16_t, string)> on_msg;   // frames from it, on the reader thread
    function<void()> on_disconnect;

    // opens the session `name`; an empty name runs without a front end
    bool start(const string& name) {
        if (name.empty())
            return true;

        shared = make_unique<ipc::Shared>();
        if (!shared->open(name)) {
            shared.reset();
            return false;
        }

        auto initial = hello();
        for (size_t at = 0; at + 8 <= initial.size();) {
            uint32_t n;
            uint16_t type;
            memcpy(&n, initial.data() + at, 4);
            memcpy(&type, initial.data() + at + 4, 2);
            shared->send(type, initial.data() + at + 8, n);
            at += 8 + n;
        }

        events = shared->word(ipc::watch).load(std::memory_order_acquire) != 0;
        connected = true;
        shared->word(ipc::ready).store(1, std::memory_order_release);

        th = thread([this] {
            heap::Scope scope(heap::Requests);
            while (!shared->word(ipc::fault).load(std::memory_order_acquire)) {
                events = shared->word(ipc::watch).load(std::memory_order_acquire) != 0;
                uint16_t type;
                string body;
                while (shared->receive(type, body))
                    if (on_msg)
                        on_msg(type, std::move(body));
                shared->wait();
            }

            connected = false;
            client++;
            if (on_disconnect)
                on_disconnect();
        });

        return true;
    }

    size_t room() {   // bytes free in the replies' ring
        return connected ? shared->reply_room() : SIZE_MAX;
    }

    // a frame to the front end, if it is there (owner: only while that client is)
    void send(uint16_t type, const void* p, size_t n, uint64_t owner = 0) {
        if (!connected || (type == F_EVENTS && !events))
            return;

        if (!owner || owner == client)
            shared->send(type, p, n);
    }
};
