#pragma once
// KV snapshots: a stream's whole state at a token boundary (every attention layer's K and V rows of its tokens, the GDN
// state and conv tails, the n-gram history, the MTP layer's K and V), so a later request whose prompt starts with
// those tokens resumes there and prefills only the rest. A hybrid model's recurrent state exists only at positions it
// ran, so snapshots are taken at the end of a prompt and at the end of a stream, and at the positions a request names
// (its cache points). The layout is in layer order, so a snapshot restores under any layer split.
// A full KV page holds a function of the tokens up to its end, so it is stored once, as a blob keyed by their hash (its
// page key), and shared by every snapshot that starts with those tokens; a snapshot's record holds its tokens, the
// slot's state and its last, partial page. Keys are 128 bits, two independent hashes of the tokens. A file's name says
// what it holds (the fingerprint, the key, a record's tokens), so a start lists the folder without opening a file.
// A save copies only the pages not stored yet, a restore only the pages not still in VRAM (the conductor keeps the keys
// of free pages, rt/main.cpp).
// A DRAM LRU (kv_dram_mib) of records and pages in front of one file each in an ephemeral folder (kv_dir): files older
// than kv_disk_days are deleted, the oldest first beyond kv_disk_gib, after a save but at most once a minute (a save
// touches the page files it refers to, at most hourly); a missing or damaged file is a miss. One worker thread does the
// device copies (through a pinned staging buffer, on its own non-blocking streams) and the disk IO, the file writes only
// while no copy waits; the conductor holds the sequence (or a finished one's slot) until its copy is done.
// The same copies park a stream that leaves VRAM (its state and every page into a host blob, nothing indexed) and
// bring it back.
#include "../src/std.h"
#include "core.h"
#include "fileio.h"
#include <cuda_runtime_api.h>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <thread>

namespace kvs {
namespace fs = std::filesystem;
using Blob = shared_ptr<vector<uint8_t>>;

// a snapshot's or a page's key: two independent 64-bit hashes of its tokens (FNV-1a, and a multiply-xorshift one),
// seeded by the fingerprint
struct Key {
    uint64_t a = 0, b = 0;
    bool operator==(const Key&) const = default;

    // in 64-bit tables: the DRAM LRU (a blob's header holds the whole key, which a load checks)
    uint64_t fold() const { return a ^ (b * 0x9e3779b97f4a7c15ull); }
};

struct KeyHash {
    size_t operator()(const Key& k) const { return (size_t)k.fold(); }
};

// a device range of a slot's state or of a page, and its bytes in host memory
struct Piece {
    int dev;
    uint8_t* d;
    size_t n;
    uint8_t* h;
};

// a save, a restore, or (no tokens) a sweep of the disk cache
struct Task {
    bool save = false;
    bool park = false;                  // a parked stream's state: saved into blob (not indexed), or restored from it
    int slot = 0, sbuf = 0;             // the slot and its current recurrent-state buffer (dense models: the undo log's rows that stood)
    vector<int> pages;                  // the stream's KV pages
    vector<Key> pk;                     // their page keys (a snapshot's)
    vector<char> have;                  // a restore: the pages that still hold their tokens, not copied
    vector<int> moved;                  // the pages the copy moves (for the UI)
    vector<int> tok;                    // the snapshot's tokens
    Key key;                            // their hash
    bool mtp_ok = false;                // the MTP layer's KV rows are whole (set by a restore)
    int src = 0;                        // a restore's source: 1 DRAM, 2 disk (some of it)
    Blob blob;                          // a parked stream's state
    size_t bytes = 0;                   // copied to or from the GPUs
    int copied = 0;                     // pages copied
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();   // queued
    double ms = 0;                      // queued to done
    atomic<int> state{ 0 };             // 0 in flight, 1 done, 2 failed (a restore found nothing usable)
};

// a file's header ("FBKV", 64 bytes). A record's: then its tokens (int32) and its body (the slot's state, the partial
// page); a page's (n 0): then its body
struct Head {
    uint32_t magic = 0x564b4246, ver = 3;
    uint64_t fp = 0;   // the fingerprint of the model and formats
    Key key;
    int32_t n = 0, mtp_ok = 0;   // tokens; the MTP layer's KV rows are whole
    uint64_t body = 0;           // body bytes
    uint64_t pad[2] = {};
};
static_assert(sizeof(Head) == 64);

// a file's name: the fingerprint and the key in hex, and for a record its tokens, with an m when its MTP rows are whole
// (<fp>-<key>.kvp, <fp>-<key>-8103m.kv)
struct Name {
    uint64_t fp = 0;
    Key key;
    int n = 0;   // 0: a page
    bool mtp = false;
    bool ok = false;   // a file of this cache

    string str() const {
        char b[80];
        const int c = snprintf(b, sizeof b, "%016llx-%016llx%016llx", (unsigned long long)fp, (unsigned long long)key.a, (unsigned long long)key.b);
        if (n)
            snprintf(b + c, sizeof b - c, "-%d%s.kv", n, mtp ? "m" : "");
        else
            snprintf(b + c, sizeof b - c, ".kvp");
        return b;
    }

    static Name parse(const fs::path& p) {
        Name f;
        unsigned long long fp, a, b;
        char m = 0;
        const string ext = p.extension().string();
        const int got = sscanf(p.stem().string().c_str(), "%16llx-%16llx%16llx-%d%c", &fp, &a, &b, &f.n, &m);
        if (got < (ext == ".kv" ? 4 : 3))
            return f;

        f.fp = fp, f.key = { a, b }, f.mtp = m == 'm';
        f.ok = f.str() == p.filename().string();   // nothing but such a name
        return f;
    }

    // what is left of an earlier run, in a folder that may hold other files: a write it did not finish, or a file an older
    // version named
    static bool stale(const fs::path& p) {
        if (p.extension() == ".tmp")
            return parse(p.parent_path() / p.stem()).ok;
        if (p.extension() != ".kv" && p.extension() != ".kvp")
            return false;

        uint32_t magic = 0;
        std::ifstream(p, std::ios::binary).read((char*)&magic, sizeof magic);
        return magic == Head{}.magic;
    }
};

struct Store {
    bool on = false;
    bool direct = true;   // disk IO bypassing the OS file cache
    string dir;
    int ctx = 4096;
    int kp = 128;                       // tokens a page
    uint64_t fp = 0;                    // model, formats, MTP: snapshots of others are ignored
    atomic<int> days{ 7 };              // the disk cache's age limit
    atomic<int> gib{ 64 };              // and size limit
    // a slot's state, or a page's first rows: their size, and their pieces (host bytes from h) if asked
    function<size_t(int slot, int sbuf, uint8_t* h, vector<Piece>*)> state;
    function<size_t(int page, int rows, uint8_t* h, vector<Piece>*)> page;
    function<void(int slot, int sbuf, const vector<cudaStream_t>& st)> settle;   // ahead of a save of a slot with sbuf > 0 (may be null)
    function<void()> wake;              // a copy done: wake the conductor
    int row = -1;                       // telemetry: the copies' row, then the files' (-1: none)
    fio::BlobLru dram;                  // whole files (records and pages) by key
    mutex mu;                           // guards the index, the page files and the queue
    unordered_map<Key, pair<int, bool>, KeyHash> idx;   // record key -> its tokens, its MTP rows are whole
    map<int, int> lens;                 // tokens -> snapshots of that length
    unordered_set<Key, KeyHash> dpage;      // page files on disk
    unordered_set<Key, KeyHash> touched;    // page files touched since the last hourly sweep (worker only)
    uint64_t t_sweep = 0;                   // the last sweep (worker only)
    deque<shared_ptr<Task>> q;
    deque<function<void()>> disk;       // file writes queued behind the copies (worker only)
    condition_variable cv;
    atomic<int> inflight{ 0 };                                             // tasks and file writes queued or running
    atomic<uint64_t> n_save{ 0 };   // saves
    atomic<uint64_t> n_dram{ 0 };   // restores from DRAM
    atomic<uint64_t> n_disk{ 0 };   // restores from disk
    atomic<uint64_t> n_fail{ 0 };   // failed restores
    vector<cudaStream_t> st;                                               // per GPU: the copies' stream
    uint8_t* pin = nullptr;                                                // the pinned staging buffer
    size_t pin_n = 0;
    thread th;

    static constexpr uint64_t PAGE = 0x9e3779b97f4a7c15ull, NOMTP = 0xbf58476d1ce4e5b9ull;   // page keys' marks

    // the hash of no tokens, and of one more
    Key seed() const { return { 1469598103934665603ull ^ fp, 0x2545f4914f6cdd1dull ^ fp }; }

    static Key step(Key h, int t) {
        h.a = (h.a ^ (uint32_t)t) * 1099511628211ull;
        h.b = (h.b ^ (uint32_t)t) * 0xff51afd7ed558ccdull;
        h.b ^= h.b >> 32;
        return h;
    }

    Key key(const int* t, int n) const {
        Key h = seed();
        for (int i = 0; i < n; i++)
            h = step(h, t[i]);
        return h;
    }

    // the page keys of the pages of the first n tokens (the last may be partial): the hash of the tokens up to each
    // page's end, marked as a page's and by whether its MTP rows are whole
    vector<Key> page_keys(const vector<int>& t, int n, bool mtp) const {
        vector<Key> k;
        Key h = seed();
        const uint64_t mark = PAGE ^ (mtp ? 0 : NOMTP);
        for (int i = 0; i < n; i++) {
            h = step(h, t[i]);
            if ((i + 1) % kp == 0 || i + 1 == n)
                k.push_back({ h.a ^ mark, h.b ^ mark });
        }
        return k;
    }

    // a page's file, or a record's of n tokens
    string path(Key k, int n = 0, bool mtp = false) const { return (fs::path(dir) / Name{ fp, k, n, mtp }.str()).string(); }

    void index(Key k, int n, bool mtp) {
        lock_guard l(mu);
        if (idx.emplace(k, pair(n, mtp)).second)
            lens[n]++;
    }

    void unindex(Key k) {
        lock_guard l(mu);
        auto it = idx.find(k);
        if (it == idx.end())
            return;

        if (!--lens[it->second.first])
            lens.erase(it->second.first);
        idx.erase(it);
    }

    bool has(Key k) {
        lock_guard l(mu);
        return idx.count(k) > 0;
    }

    bool on_disk(Key pk) {
        lock_guard l(mu);
        return dpage.count(pk) > 0;
    }

    // a page in DRAM or on disk (touch: as a use in the DRAM LRU)
    bool stored(Key pk, bool touch = false) {
        if (touch && dram.find(pk.fold()))
            return true;

        if (!touch) {
            lock_guard l(dram.mu);
            if (dram.at.count(pk.fold()))
                return true;
        }

        return on_disk(pk);
    }

    // the longest snapshot that is a proper prefix of tok (a restored stream must still run one token for its logits)
    // and that ok allows; mtp: its MTP rows are whole
    int match(const vector<int>& tok, Key& k, bool& mtp, const function<bool(int)>& ok) {
        vector<Key> h(tok.size() + 1);   // the hash of each prefix
        h[0] = seed();
        for (size_t i = 0; i < tok.size(); i++)
            h[i + 1] = step(h[i], tok[i]);
        lock_guard l(mu);
        for (auto it = lens.rbegin(); it != lens.rend(); ++it) {
            if (it->first < (int)tok.size() && idx.count(h[it->first]) && ok(it->first)) {
                k = h[it->first];
                mtp = idx[k].second;
                return it->first;
            }
        }

        return 0;
    }

    void start(int ndev) {
        heap::Scope scope(heap::Snapshots);
        dram.tag = heap::Snapshots;
        std::error_code ec;
        fs::create_directories(dir, ec);
        const uint64_t t0 = now_ns();
        scan();
        const double ms = (now_ns() - t0) / 1e6;
        st.resize(ndev);
        for (int d = 0; d < ndev; d++) {
            cudaSetDevice(d);
            cudaStreamCreateWithFlags(&st[d], cudaStreamNonBlocking);
        }

        cudaSetDevice(0);
        pin_n = state(0, 0, nullptr, nullptr) + (size_t)((std::min(ctx, 4096) + kp - 1) / kp) * page(0, kp, nullptr, nullptr);
        if (cudaHostAlloc((void**)&pin, pin_n, cudaHostAllocPortable) != cudaSuccess) {
            fprintf(stderr, "KV store: cannot allocate pinned staging for snapshots and parking\n");
            std::_Exit(1);
        }

        th = thread([this] { loop(); });
        lock_guard l(mu);
        printf("KV snapshots: %zu on disk in %s (%zu pages; listed in %.0f ms), DRAM cache %zu MiB, staging %zu MiB\n", idx.size(),
               dir.c_str(), dpage.size(), ms, dram.cap >> 20, pin_n >> 20);
    }

    // other formats: the snapshots on disk indexed again (nothing in flight)
    void reindex() {
        {
            lock_guard l(mu);
            idx.clear();
            lens.clear();
            dpage.clear();
        }

        touched.clear();
        scan();
    }

    shared_ptr<Task> push(shared_ptr<Task> t) {
        inflight++;
        {
            lock_guard l(mu);
            q.push_back(t);
        }

        cv.notify_one();
        return t;
    }

    shared_ptr<Task> save(int slot, int sbuf, const vector<int>& pages, const vector<int>& tok, bool mtp_ok) {
        auto t = make_shared<Task>();
        const int n = (int)tok.size();
        t->save = true;
        t->slot = slot;
        t->sbuf = sbuf;
        t->pages = pages;
        t->tok = tok;
        t->key = key(tok.data(), n);
        t->mtp_ok = mtp_ok;
        t->pk = page_keys(tok, n, mtp_ok);
        for (size_t k = 0; k < t->pk.size(); k++)   // the partial page, and the full ones not stored yet
            if ((int)(k + 1) * kp > n || !stored(t->pk[k]))
                t->moved.push_back(pages[k]);
        index(t->key, n, mtp_ok);   // matchable at once: a restore queued after this save runs after it
        return push(t);
    }

    // a snapshot into a slot and pages (pk: their page keys; have: the pages that still hold their tokens)
    shared_ptr<Task> restore(int slot, const vector<int>& pages, vector<Key> pk, vector<char> have, Key k, const vector<int>& tok,
                             bool mtp_ok) {
        auto t = make_shared<Task>();
        t->mtp_ok = mtp_ok;
        t->slot = slot;
        t->pages = pages;
        t->key = k;
        t->tok = tok;
        for (size_t i = 0; i < pk.size(); i++)
            if (!have[i])
                t->moved.push_back(pages[i]);
        t->pk = std::move(pk);
        t->have = std::move(have);
        return push(t);
    }

    // a stream leaving VRAM: its state (n tokens) into the task's blob
    shared_ptr<Task> park(int slot, int sbuf, const vector<int>& pages, const vector<int>& tok, bool mtp_ok) {
        auto t = make_shared<Task>();
        t->save = true;
        t->park = true;
        t->slot = slot;
        t->sbuf = sbuf;
        t->pages = pages;
        t->tok = tok;
        t->mtp_ok = mtp_ok;
        t->moved.assign(pages.begin(), pages.begin() + (tok.size() + kp - 1) / kp);
        return push(t);
    }

    // a parked stream back into a slot and pages (its recurrent state into buffer 0; have: pages that still hold their
    // tokens)
    shared_ptr<Task> unpark(int slot, const vector<int>& pages, const vector<int>& tok, Blob blob, vector<Key> pk, vector<char> have) {
        auto t = make_shared<Task>();
        t->park = true;
        t->slot = slot;
        t->pages = pages;
        t->tok = tok;
        t->blob = std::move(blob);
        for (size_t i = 0; i < pk.size(); i++)
            if (!have[i])
                t->moved.push_back(pages[i]);
        t->pk = std::move(pk);
        t->have = std::move(have);
        return push(t);
    }

    void sweep_later() { push(make_shared<Task>()); }   // a task without tokens: sweep only

    bool old(const fs::directory_entry& e) const {
        std::error_code ec;
        return fs::file_time_type::clock::now() - e.last_write_time(ec) > std::chrono::hours(24) * std::max(0, days.load());
    }

    // this model's files into the index
    void scan() {
        std::error_code ec;
        for (auto& e : fs::directory_iterator(dir, ec)) {
            const Name f = Name::parse(e.path());
            if (!f.ok || f.fp != fp || old(e))
                continue;

            if (f.n) {
                index(f.key, f.n, f.mtp);
            } else {
                lock_guard l(mu);
                dpage.insert(f.key);
            }
        }
    }

    // files go: those older than days, then the oldest beyond gib (first: an earlier run's leftovers too)
    void sweep(bool first) {
        std::error_code ec;
        vector<pair<fs::file_time_type, fs::path>> all;
        size_t total = 0;
        auto drop = [&](const fs::path& p) {
            const Name f = Name::parse(p);
            fs::remove(p, ec);
            if (!f.ok || f.fp != fp)
                return;

            if (f.n) {
                unindex(f.key);
            } else {
                lock_guard l(mu);
                dpage.erase(f.key);
            }
        };
        for (auto& e : fs::directory_iterator(dir, ec)) {
            const Name f = Name::parse(e.path());
            if (f.ok ? old(e) : first && Name::stale(e.path())) {
                drop(e.path());
            } else if (f.ok) {
                all.push_back({ e.last_write_time(ec), e.path() });
                total += (size_t)e.file_size(ec);
            }
        }

        std::sort(all.begin(), all.end());
        for (auto& [t, p] : all) {
            if (total <= ((size_t)std::max(0, gib.load()) << 30))
                break;

            total -= (size_t)fs::file_size(p, ec);
            drop(p);
        }

        t_sweep = now_ns();
    }

    // a span on the timeline: a copy (step: its tokens, layer: pages copied, wave: 1 a park) or a file (aux: KiB)
    void span(uint64_t t0, bool out, bool file, size_t bytes, int n = 0, int pages = -1, bool park = false) {
        if (row >= 0)
            g_tel.emit({ t0, now_ns(), (uint32_t)n, (uint32_t)std::min<size_t>(bytes >> 10, UINT32_MAX), (uint16_t)(row + file),
                         out ? K_KVOUT : K_KVIN, (uint8_t)park, (int16_t)pages, 0 });
    }

    // file writes wait for the copies: a stream waits for its copy, nobody for a file
    void later(function<void()> f) {
        inflight++;
        disk.push_back(std::move(f));
    }

    void loop() {
        heap::Scope scope(heap::Snapshots);
        cudaSetDevice(0);
        later([this] { sweep(true); });
        for (;;) {
            shared_ptr<Task> t;
            {
                unique_lock l(mu);
                if (disk.empty())
                    cv.wait(l, [&] { return !q.empty(); });
                if (!q.empty()) {
                    t = q.front();
                    q.pop_front();
                }
            }

            if (!t) {
                auto f = std::move(disk.front());
                disk.pop_front();
                f();
                inflight--;
                continue;
            }

            const uint64_t t0 = now_ns();
            if (t->tok.empty()) {
                touched.clear();
                sweep(false);
            } else if (t->save) {
                do_save(*t);
            } else {
                do_restore(*t);
            }
            if (!t->tok.empty())
                span(t0, t->save, false, t->bytes, (int)t->tok.size(), t->park ? (int)t->moved.size() : t->copied, t->park);
            if (!t->tok.empty() && !t->park)
                printf("KV %s of %zu tokens: %.0f MiB, %d of %zu pages copied, %.0f ms\n", t->save ? "save" : "restore", t->tok.size(),
                       t->bytes / 1048576.0, t->copied, t->pk.size(), t->ms);
            inflight--;
            if (wake)
                wake();
        }
    }

    // the pieces through the pinned staging buffer, a window at a time (a piece may span windows)
    void copy(const vector<Piece>& ps, bool d2h, Task& t) {
        size_t i = 0, done = 0;   // the next piece, and its bytes staged before
        while (i < ps.size()) {
            vector<pair<uint8_t*, size_t>> back;   // d2h: where the window's bytes go
            size_t used = 0;
            while (i < ps.size() && used < pin_n) {
                const Piece& p = ps[i];
                const size_t c = std::min(p.n - done, pin_n - used);
                cudaSetDevice(p.dev);
                if (d2h) {
                    cudaMemcpyAsync(pin + used, p.d + done, c, cudaMemcpyDeviceToHost, st[p.dev]);
                    back.push_back({ p.h + done, c });
                } else {
                    memcpy(pin + used, p.h + done, c);
                    cudaMemcpyAsync(p.d + done, pin + used, c, cudaMemcpyHostToDevice, st[p.dev]);
                }

                used += c;
                done += c;
                if (done == p.n)
                    i++, done = 0;
            }

            for (int d = 0; d < (int)st.size(); d++) {
                cudaSetDevice(d);
                cudaStreamSynchronize(st[d]);
            }

            size_t o = 0;
            for (auto& [h, c] : back) {
                memcpy(h, pin + o, c);
                o += c;
            }

            t.bytes += used;
        }
    }

    // a file's blob: its header, then body bytes (after n tokens for a record)
    Blob make(Key k, int n, bool mtp, size_t body) {
        Head h;
        h.fp = fp;
        h.key = k;
        h.n = n;
        h.mtp_ok = mtp;
        h.body = body;
        auto b = make_shared<vector<uint8_t>>(sizeof h + (size_t)n * 4 + body);
        memcpy(b->data(), &h, sizeof h);
        return b;
    }

    // a file of this model, key, tokens (0: a page) and body size from DRAM, else from disk (then kept in DRAM); src 2 when
    // read
    Blob load(Key k, int n, bool mtp, size_t body, int& src) {
        Blob b = dram.find(k.fold());
        const bool mem = b != nullptr;
        if (!mem && days > 0) {
            const uint64_t t0 = now_ns();
            fio::File f;
            if (f.init(path(k, n, mtp), direct)) {
                b = make_shared<vector<uint8_t>>(f.size);
                if (!f.read(0, f.size, b->data()))
                    b.reset();
                span(t0, false, true, f.size);
            }

            src = 2;
        }

        Head h;
        const size_t size = sizeof h + (size_t)n * 4 + body;
        if (b && b->size() >= sizeof h)
            memcpy(&h, b->data(), sizeof h);
        if (!b || h.magic != Head{}.magic || h.ver != Head{}.ver || h.fp != fp || h.key != k || h.n != n || h.body != body ||
            b->size() < size)
            return nullptr;

        if (!mem) {   // read from disk (direct reads round up)
            b->resize(size);
            dram.put(k.fold(), b);
        }

        return b;
    }

    void do_save(Task& t) {
        const int n = (int)t.tok.size(), nf = n / kp, tail = n % kp;
        vector<Piece> ps;
        if (t.sbuf && settle)
            settle(t.slot, t.sbuf, st);
        if (t.park) {
            heap::Scope scope(heap::Parked);
            size_t body = state(t.slot, t.sbuf, nullptr, nullptr);
            for (int k = 0; k * kp < n; k++)
                body += page(0, std::min(kp, n - k * kp), nullptr, nullptr);
            t.blob = make_shared<vector<uint8_t>>(body);
            uint8_t* h = t.blob->data();
            h += state(t.slot, t.sbuf, h, &ps);
            for (int k = 0; k * kp < n; k++)
                h += page(t.pages[k], std::min(kp, n - k * kp), h, &ps);
            copy(ps, true, t);
            t.state = 1;
            return;
        }

        // the full pages not stored yet, a blob each
        const size_t pb = page(0, kp, nullptr, nullptr);
        vector<Blob> fresh(nf);
        for (int k = 0; k < nf; k++) {
            if (stored(t.pk[k], true))
                continue;

            fresh[k] = make(t.pk[k], 0, t.mtp_ok, pb);
            t.copied++;
            page(t.pages[k], kp, fresh[k]->data() + sizeof(Head), &ps);
        }

        // the record: its tokens, the slot's state, the partial page
        const size_t sb = state(t.slot, t.sbuf, nullptr, nullptr), body = sb + (tail ? page(0, tail, nullptr, nullptr) : 0);
        Blob r = make(t.key, n, t.mtp_ok, body);
        uint8_t* h = r->data() + sizeof(Head);
        memcpy(h, t.tok.data(), (size_t)n * 4);
        h += (size_t)n * 4;
        state(t.slot, t.sbuf, h, &ps);
        if (tail) {
            page(t.pages[nf], tail, h + sb, &ps);
            t.copied++;
        }

        copy(ps, true, t);
        for (int k = 0; k < nf; k++)
            if (fresh[k])
                dram.put(t.pk[k].fold(), fresh[k]);
        dram.put(t.key.fold(), r);
        t.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t.t0).count();
        t.state = 1;   // the slot may run again: the rest works from host memory
        if (wake)
            wake();
        n_save++;
        if (days > 0) {   // the files, behind any copies queued since: its pages' (written once, touched while records
                          // refer to them), its record, then a sweep if the last was a minute ago
            vector<Key> touch;
            for (int k = 0; k < nf; k++) {
                const Key pk = t.pk[k];
                if (on_disk(pk)) {
                    if (touched.insert(pk).second)
                        touch.push_back(pk);
                    continue;
                }

                Blob b = fresh[k] ? fresh[k] : dram.find(pk.fold());
                if (!b)
                    continue;

                {
                    lock_guard l(mu);
                    dpage.insert(pk);
                }

                touched.insert(pk);
                later([this, pk, b] {
                    const uint64_t t0 = now_ns();
                    std::error_code ec;
                    fs::create_directories(dir, ec);   // the folder may have been deleted since
                    if (!fio::write_file(path(pk), b->data(), b->size(), direct)) {
                        lock_guard l(mu);
                        dpage.erase(pk);
                    }
                    span(t0, true, true, b->size());
                });
            }

            later([this, touch, file = path(t.key, n, t.mtp_ok), r] {
                const uint64_t t0 = now_ns();
                std::error_code ec;
                for (const Key& pk : touch)
                    fs::last_write_time(path(pk), fs::file_time_type::clock::now(), ec);
                fs::create_directories(dir, ec);
                if (!fio::write_file(file, r->data(), r->size(), direct))
                    fprintf(stderr, "KV store: cannot write %s\n", file.c_str());
                if (now_ns() - t_sweep > 60000000000ull)   // a full folder takes tens of milliseconds to list
                    sweep(false);
                span(t0, true, true, r->size());
            });
        }
    }

    void do_restore(Task& t) {
        const int n = (int)t.tok.size(), nf = n / kp, tail = n % kp;
        vector<Piece> ps;
        if (t.park) {
            uint8_t* h = t.blob->data();
            h += state(t.slot, 0, h, &ps);
            for (int k = 0; k * kp < n; k++) {
                const int rows = std::min(kp, n - k * kp);
                h += t.have[k] ? page(0, rows, nullptr, nullptr) : page(t.pages[k], rows, h, &ps);
            }
            copy(ps, false, t);
            t.state = 1;
            return;
        }

        // its record (these tokens with this model, formats and layout) and the pages not in VRAM, or a failure
        t.src = 1;
        const size_t sb = state(0, 0, nullptr, nullptr), body = sb + (tail ? page(0, tail, nullptr, nullptr) : 0);
        const size_t pb = page(0, kp, nullptr, nullptr);
        Blob r = load(t.key, n, t.mtp_ok, body, t.src);
        bool ok = r && !memcmp(r->data() + sizeof(Head), t.tok.data(), (size_t)n * 4);
        vector<Blob> keep;
        if (ok) {
            uint8_t* h = r->data() + sizeof(Head) + (size_t)n * 4;
            state(t.slot, 0, h, &ps);
            if (tail && !t.have[nf]) {
                page(t.pages[nf], tail, h + sb, &ps);
                t.copied++;
            }

            for (int k = 0; ok && k < nf; k++) {
                if (t.have[k])
                    continue;

                Blob b = load(t.pk[k], 0, false, pb, t.src);
                ok = b != nullptr;
                if (ok) {
                    page(t.pages[k], kp, b->data() + sizeof(Head), &ps);
                    keep.push_back(b);
                    t.copied++;
                }
            }
        }

        if (!ok) {
            unindex(t.key);
            dram.erase(t.key.fold());
            n_fail++;
            t.state = 2;
            return;
        }

        Head hd;
        memcpy(&hd, r->data(), sizeof hd);
        copy(ps, false, t);
        t.mtp_ok = hd.mtp_ok;
        (t.src == 1 ? n_dram : n_disk)++;
        t.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t.t0).count();
        t.state = 1;
    }
};
}   // namespace kvs
