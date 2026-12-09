// Shared top-k / top-p / temperature sampler for native Metal & Vulkan stages.
// Fast path: when temperature <= 0, callers use GPU argmax_vocab with zero CPU readback.
#ifndef QWEN4_SAMPLER_H
#define QWEN4_SAMPLER_H

#include <math.h>
#include <stdint.h>

typedef struct {
    float temperature;
    float top_p;
    uint32_t top_k;
    uint64_t rng;
} Qwen4Sampler;

static inline uint64_t qwen4_rng_next(uint64_t *state) {
    uint64_t x = *state;
    if (x == 0) x = 0x9e3779b97f4a7c15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545f4914f6cdd1dULL;
}

static inline float qwen4_rng_uniform(uint64_t *state) {
    return (float)((qwen4_rng_next(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

static inline void qwen4_sampler_configure(Qwen4Sampler *s, float temperature, float top_p, uint32_t top_k, uint64_t seed) {
    s->temperature = temperature > 0.0f ? temperature : 0.0f;
    s->top_p = (top_p > 0.0f && top_p <= 1.0f) ? top_p : 1.0f;
    s->top_k = top_k;
    if (seed != 0) s->rng = seed;
    else if (s->rng == 0) s->rng = 0x9e3779b97f4a7c15ULL;
}

static inline uint32_t qwen4_sample_logits(const float *logits, uint32_t vocab, Qwen4Sampler *s) {
    if (!logits || vocab == 0) return 0;
    if (s->temperature <= 0.0f) {
        uint32_t best = 0;
        float best_v = logits[0];
        for (uint32_t i = 1; i < vocab; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    // Maintain a bounded top-K candidate buffer (K <= 256, default 64) in one O(V) pass.
    uint32_t K = (s->top_k > 0 && s->top_k <= 256) ? s->top_k : 64;
    if (K > vocab) K = vocab;
    float vals[256];
    uint32_t ids[256];
    uint32_t count = 0;
    uint32_t min_idx = 0;
    float min_val = 1e30f;

    for (uint32_t i = 0; i < vocab; i++) {
        float v = logits[i];
        if (count < K) {
            vals[count] = v;
            ids[count] = i;
            if (v < min_val) { min_val = v; min_idx = count; }
            count++;
        } else if (v > min_val) {
            vals[min_idx] = v;
            ids[min_idx] = i;
            min_val = vals[0];
            min_idx = 0;
            for (uint32_t j = 1; j < K; j++) {
                if (vals[j] < min_val) { min_val = vals[j]; min_idx = j; }
            }
        }
    }

    // Sort top-K candidates descending (insertion sort on <= 256 items)
    for (uint32_t i = 1; i < count; i++) {
        float kv = vals[i];
        uint32_t ki = ids[i];
        uint32_t j = i;
        while (j > 0 && vals[j - 1] < kv) {
            vals[j] = vals[j - 1];
            ids[j] = ids[j - 1];
            j--;
        }
        vals[j] = kv;
        ids[j] = ki;
    }

    float max_v = vals[0];
    float inv_t = 1.0f / s->temperature;
    float sum = 0.0f;
    for (uint32_t i = 0; i < count; i++) {
        vals[i] = expf((vals[i] - max_v) * inv_t);
        sum += vals[i];
    }
    if (!(sum > 0.0f)) return ids[0];

    // Nucleus (top-p) truncation
    float cutoff = s->top_p < 1.0f ? s->top_p * sum : sum;
    float cum = 0.0f;
    uint32_t keep = 0;
    for (uint32_t i = 0; i < count; i++) {
        cum += vals[i];
        keep = i + 1;
        if (cum >= cutoff) break;
    }

    float r = qwen4_rng_uniform(&s->rng) * cum;
    float acc = 0.0f;
    for (uint32_t i = 0; i < keep; i++) {
        acc += vals[i];
        if (r <= acc) return ids[i];
    }
    return ids[keep - 1];
}

#endif
