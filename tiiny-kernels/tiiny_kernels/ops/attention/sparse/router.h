#pragma once
// Deterministic RV0 top-p KV block selector for Q768 x K1024 (head_group = 4) sparse attention.
// Consumes precomputed FP16 routing_scores [1, H/4, qPairs, ScoreCols] and emits sorted KV block IDs.

#include "mask.h"

namespace sparse {

HDPL_KEYWORD_DEVICE inline float fp16ToF32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant       = h & 0x3FFu;
    uint32_t bits       = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while (!(mant & 0x400u)) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            bits = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    union {
        uint32_t u;
        float f;
    } cvt;

    cvt.u = bits;
    return cvt.f;
}

// Fast exp(x) for x <= 0 using range reduction to 2^k * 2^f (f in [0, 1)) with 4th-degree minimax poly.
// Max relative error < 2e-5; zero libm dependency.
HDPL_KEYWORD_DEVICE inline float fastExpNonPos(float x) {
    if (x <= -80.0f) {
        return 0.0f;
    }
    const float z = x * 1.44269504f;
    int k         = static_cast<int>(z);
    if (static_cast<float>(k) > z) {
        --k;
    }
    if (k < -126) {
        return 0.0f;
    }
    const float f = z - static_cast<float>(k);
    const float poly =
        1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * (0.00961813f + f * 0.00133336f))));

    union {
        uint32_t u;
        float f;
    } scale;

    scale.u = static_cast<uint32_t>(k + 127) << 23;
    return poly * scale.f;
}

// Shared softmax + Shell-sort top-p block selection tail over visible KV blocks.
HDPL_KEYWORD_DEVICE inline unsigned finishTopPSelect(const uint8_t *visId, const float *val, unsigned visCount,
                                                     float maxVal, unsigned blocks, float p,
                                                     const BlockMask &mand, uint8_t *outIds) {
    float weight[128];
    uint8_t cand[128];
    unsigned candCount = 0u;
    float sumW         = 0.0f;
    float acc          = 0.0f;
    for (unsigned k = 0u; k < visCount; ++k) {
        const float w = fastExpNonPos(val[k] - maxVal);
        weight[k]     = w;
        sumW += w;
        if (mand.test(visId[k])) {
            acc += w;
        } else {
            cand[candCount++] = static_cast<uint8_t>(k);
        }
    }

    BlockMask keep     = mand;
    const float target = p * sumW;
    if (acc < target && candCount > 0u) {
        // Shell sort non-mandatory candidates in descending probability order (<= 128 elements).
        static constexpr unsigned gaps[] = {57, 23, 10, 4, 1};
        for (unsigned g = 0u; g < 5u; ++g) {
            const unsigned gap = gaps[g];
            for (unsigned i = gap; i < candCount; ++i) {
                const uint8_t tmp = cand[i];
                const float wTmp  = weight[tmp];
                unsigned j        = i;
                while (j >= gap && weight[cand[j - gap]] < wTmp) {
                    cand[j] = cand[j - gap];
                    j -= gap;
                }
                cand[j] = tmp;
            }
        }
        for (unsigned i = 0u; i < candCount && acc < target; ++i) {
            const unsigned k = cand[i];
            keep.set(visId[k]);
            acc += weight[k];
        }
    }

    unsigned count = 0u;
    for (unsigned b = 0u; b < blocks; ++b) {
        if (keep.test(b)) {
            outIds[count++] = static_cast<uint8_t>(b);
        }
    }
    return count;
}

// Select KV blocks in ascending order for one (head_group, query_window) given FP16 routing logits.
// Mandatory blocks (self-overlap + last visible boundary block) are always included and count toward p.
HDPL_KEYWORD_DEVICE inline unsigned selectSparseBlocks(const uint16_t *scoresRow, unsigned blocks, unsigned row,
                                                       unsigned winRows, unsigned activeLen, float p, float scoreScale,
                                                       const BlockMask &hidden, uint8_t *outIds) {
    int lastVis = -1;
    for (int b = static_cast<int>(blocks) - 1; b >= 0; --b) {
        if (!hidden.test(static_cast<unsigned>(b))) {
            lastVis = b;
            break;
        }
    }
    if (lastVis < 0) {
        return 0;
    }

    if (p >= 1.0f) {
        unsigned count = 0;
        for (unsigned b = 0; b < blocks; ++b) {
            if (!hidden.test(b)) {
                outIds[count++] = static_cast<uint8_t>(b);
            }
        }
        return count;
    }

    BlockMask mand{};
    const unsigned endRow = (row + winRows < activeLen) ? (row + winRows) : activeLen;
    if (endRow > row) {
        const unsigned selfStart = row / 1024;
        const unsigned selfEnd   = (endRow - 1) / 1024;
        for (unsigned b = selfStart; b <= selfEnd && b < blocks; ++b) {
            if (!hidden.test(b)) {
                mand.set(b);
            }
        }
    }
    mand.set(static_cast<unsigned>(lastVis));

    if (p <= 0.0f) {
        unsigned count = 0;
        for (unsigned b = 0; b < blocks; ++b) {
            if (mand.test(b)) {
                outIds[count++] = static_cast<uint8_t>(b);
            }
        }
        return count;
    }

    uint8_t visId[128];
    float val[128];
    unsigned visCount = 0;
    float maxVal      = -1e30f;
    for (unsigned b = 0; b < blocks; ++b) {
        if (hidden.test(b)) {
            continue;
        }
        const float s   = fp16ToF32(scoresRow[b]) * scoreScale;
        visId[visCount] = static_cast<uint8_t>(b);
        val[visCount]   = s;
        if (s > maxVal) {
            maxVal = s;
        }
        ++visCount;
    }

    return finishTopPSelect(visId, val, visCount, maxVal, blocks, p, mand, outIds);
}

// Split-KV variant: unified block index b in [0..pBlocks+cBlocks-1], reading scoresRow[b] for prefix
// and scoresRow[prefixMaxBlocks + (b - pBlocks)] for current target blocks.
HDPL_KEYWORD_DEVICE inline unsigned selectSplitSparseBlocks(const uint16_t *scoresRow, unsigned pBlocks,
                                                            unsigned cBlocks, unsigned prefixMaxBlocks, unsigned row,
                                                            unsigned winRows, unsigned curLen, float p,
                                                            float scoreScale, const BlockMask &hidden,
                                                            uint8_t *outIds) {
    const unsigned blocks = pBlocks + cBlocks;
    if (blocks == 0u) {
        return 0u;
    }

    int lastVisPref = -1;
    for (int b = static_cast<int>(pBlocks) - 1; b >= 0; --b) {
        if (!hidden.test(static_cast<unsigned>(b))) {
            lastVisPref = b;
            break;
        }
    }
    int lastVisCur = -1;
    for (int b = static_cast<int>(blocks) - 1; b >= static_cast<int>(pBlocks); --b) {
        if (!hidden.test(static_cast<unsigned>(b))) {
            lastVisCur = b;
            break;
        }
    }
    if (lastVisPref < 0 && lastVisCur < 0) {
        return 0u;
    }

    if (p >= 1.0f) {
        unsigned count = 0u;
        for (unsigned b = 0u; b < blocks; ++b) {
            if (!hidden.test(b)) {
                outIds[count++] = static_cast<uint8_t>(b);
            }
        }
        return count;
    }

    BlockMask mand{};
    if (pBlocks > 0u && !hidden.test(0u)) {
        mand.set(0u);
    }
    if (lastVisPref >= 0) {
        mand.set(static_cast<unsigned>(lastVisPref));
    }
    if (lastVisCur >= 0) {
        mand.set(static_cast<unsigned>(lastVisCur));
    }
    const unsigned endRow = (row + winRows < curLen) ? (row + winRows) : curLen;
    if (endRow > row && cBlocks > 0u) {
        const unsigned selfStart = pBlocks + row / 1024u;
        const unsigned selfEnd   = pBlocks + (endRow - 1u) / 1024u;
        for (unsigned b = selfStart; b <= selfEnd && b < blocks; ++b) {
            if (!hidden.test(b)) {
                mand.set(b);
            }
        }
    }

    if (p <= 0.0f) {
        unsigned count = 0u;
        for (unsigned b = 0u; b < blocks; ++b) {
            if (mand.test(b)) {
                outIds[count++] = static_cast<uint8_t>(b);
            }
        }
        return count;
    }

    uint8_t visId[128];
    float val[128];
    unsigned visCount = 0u;
    float maxVal      = -1e30f;
    for (unsigned b = 0u; b < blocks; ++b) {
        if (hidden.test(b)) {
            continue;
        }
        const unsigned scoreCol = (b < pBlocks) ? b : (prefixMaxBlocks + (b - pBlocks));
        const float s           = fp16ToF32(scoresRow[scoreCol]) * scoreScale;
        visId[visCount]         = static_cast<uint8_t>(b);
        val[visCount]           = s;
        if (s > maxVal) {
            maxVal = s;
        }
        ++visCount;
    }

    return finishTopPSelect(visId, val, visCount, maxVal, blocks, p, mand, outIds);
}

} // namespace sparse
