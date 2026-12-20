#ifndef SIM_RNG_H
#define SIM_RNG_H

#include <stdint.h>

#ifdef __CUDACC__
#define SIM_HD __host__ __device__
#else
#define SIM_HD
#endif

SIM_HD static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

SIM_HD static inline int infection_trial(
    uint64_t seed, int step, int node,
    int neighbor, int probability
) {
    uint64_t pair =
        ((uint64_t)(uint32_t)node << 32) |
        (uint32_t)neighbor;

    uint64_t key = seed ^ mix64(pair) ^
                   mix64((uint64_t)step);

    uint64_t randomValue = mix64(key) >> 32;

    uint64_t threshold =
        ((uint64_t)probability << 32) / 100;

    return randomValue < threshold;
}

#endif
