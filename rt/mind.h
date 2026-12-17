#pragma once
// What a picture that follows a reply is painted from (rt/dream.h): the DFlash2 drafter's taps of the followed sequence's
// last rows (a dense model's last layer's rows before its norm, Mistral 5 Nano's head's read before its norm). Its steps
// leave them here (rt/qfn.h, rt/dense.h, rt/m5n.h), the image model's GPU projects them.
#include "../src/std.h"
#include <cstring>

struct Mind {
    static constexpr int RING = 256;   // positions kept
    static constexpr int STEP = 64;    // rows a step leaves at most: its last ones

    int K = 0;                  // floats a row (0: no projection loaded)
    int special = 0;            // token ids from here on are the chat template's: not in a picture
    int first = 0;              // nor those below this (Mistral 5 Nano's: its first 1000)
    bool ready = false;         // the language model has such taps (set before its stages are laid out)
    atomic<uint32_t> id{ 0 };   // the followed sequence (0: none)

    // the conductor: the sequence to follow, its tokens run so far
    void watch(uint32_t seq, int n) {
        lock_guard l(mu);
        if (seq && seq != id) {
            rows.resize((size_t)RING * K);
            pos.assign(RING, -1);
            tok.assign(RING, 0);
        }
        if (seq)
            len = n;
        id = seq;
    }

    // n rows of a step: a rejected draft's stays until the next step's row at its position, past len
    void put(uint32_t seq, const int* p, const int* t, const float* x, int n) {
        lock_guard l(mu);
        if (seq != id)
            return;

        for (int i = 0; i < n; i++) {
            const int at = p[i] % RING;
            pos[at] = p[i];
            tok[at] = t[i];
            memcpy(&rows[(size_t)at * K], x + (size_t)i * K, K * 4);
        }
    }

    // the last rows, `most` of them at most, oldest first; upto: the tokens run
    int take(float* x, int most, int& upto) {
        lock_guard l(mu);
        upto = len;
        vector<int> at;
        for (int p = len - 1; p >= 0 && pos.size() && pos[p % RING] == p && (int)at.size() < most; p--)
            if (tok[p % RING] >= first && tok[p % RING] < special)
                at.push_back(p % RING);
        for (size_t i = 0; i < at.size(); i++)
            memcpy(x + i * K, &rows[(size_t)at[at.size() - 1 - i] * K], K * 4);
        return (int)at.size();
    }

private:
    mutex mu;
    int len = 0;
    vector<int> pos, tok;
    vector<float> rows;
};

inline Mind g_mind;
