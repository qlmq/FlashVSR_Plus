"""Stream attention in INT8 (``--attn-kernel int8_block_sparse``), with the learned block mask.

Like block_sparse, a window of 128 queries attends to the selected windows of 128 keys. Here the
scores and the weighted sums are both INT8 matrix products, and the KV cache stays in INT8 between
the chunks (half the host memory and transfers):

* queries have a scale for each row, keys one for each 64 rows, values one for each channel of a
  window;
* keys are stored minus their head's mean over the first chunk (SageAttention's smoothing). That
  adds one constant to all scores of a query, which the softmax ignores, so the mean has to stay
  the same for as long as its keys are cached;
* the softmax runs in FP32 and its results become UINT8 (0...255).

Relative error against FP32 on real Q, K and V: 0.008 to 0.012. 4K, a sparse layer: 202 ms
(block_sparse: 585 ms), a sliding one: 12.0 ms (36.5 ms). Q, K, V and the results are BF16 or FP16,
like the DiT.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch

from ..nvrtc import NvrtcKernel, processors
from .sparse import packed_mask

HEAD_DIM = 128
# A window of keys: INT8 [128 rows][8 pieces of 16 channels], the scales of its halves (FP32) and 8
# unused bytes, and the mean of its rows as they came (FP32 [128], for the draft mask).
KEY_BYTES = 128 * 128 + 16 + 512
# A window of values: INT8 [128 channels][8 pieces of 16 rows] and a scale for each channel (FP32).
VALUE_BYTES = 128 * 128 + 512
_SLOTS = 3
_SHARED = _SLOTS * (2 * 128 * 128 + 512 + 16) + 64

# Also for fp16.py. FP16: Q, K, V and the results are FP16, else BF16.
C_COMMON = r"""
typedef unsigned short u16;
#define INLINE __device__ __forceinline__
#define UNROLL _Pragma("unroll")
#define D 128

#if FP16
INLINE float to_float(unsigned v) {
    float r;
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"((u16)v));
    return r;
}
#define TO_PAIR "cvt.rn.f16x2.f32"
#else
INLINE float to_float(unsigned v) { return __uint_as_float(v << 16); }
#define TO_PAIR "cvt.rn.bf16x2.f32"
#endif
INLINE unsigned pair(float low, float high) {
    unsigned r;
    asm(TO_PAIR " %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
    return r;
}
INLINE float exp2_(float v) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}
INLINE float over_row(float v) {  // the highest of the four lanes that share a row
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
}
INLINE unsigned shared_address(const void* p) {
    unsigned address;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(address) : "l"(p));
    return address;
}
INLINE void copy16(unsigned to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from));
}
INLINE void load_matrix(unsigned address, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
"""

_COMMON = C_COMMON + r"""
#define MAGIC 12582912.f        // 1.5 * 2^23: for |n| < 2^22 the bits of MAGIC + n are MAGIC_BITS + n
#define MAGIC_BITS 0x4B400000

// Where 16 bytes of a row are. Shuffled, so that ldmatrix, which reads 8 rows at once, finds them
// in different banks of the shared memory.
INLINE int place(int row, int piece) { return row * 128 + ((piece ^ (row & 7)) << 4); }

// The low bytes: of whole numbers after adding MAGIC, two's complement.
INLINE unsigned bytes4(const unsigned* q) {
    return __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
}
"""

_PACK = _COMMON + r"""
// IN: [heads, windows, 128, D], CENTER: FP32 [heads, D].
extern "C" __global__ void pack_keys(const uint2* __restrict__ IN, const float4* __restrict__ CENTER, char* __restrict__ OUT,
                                     int windows, int stride) {
    // blockIdx.x: a window, blockIdx.y: a head. A thread has 16 channels of every 32nd row.
    __shared__ float highest[2][8];
    __shared__ float4 sums[8][D / 4];
    const int warp = threadIdx.x / 32, piece = threadIdx.x % 8, first = threadIdx.x / 8;
    const uint2* in = IN + ((size_t)blockIdx.y * windows + blockIdx.x) * (128 * D / 4);
    char* out = OUT + ((size_t)blockIdx.y * stride + blockIdx.x) * KEY_BYTES;
    float v[4][16], high[2] = {1e-8f, 1e-8f};
    UNROLL for (int c = 0; c < 4; ++c) {
        const float4 center = CENTER[blockIdx.y * (D / 4) + piece * 4 + c];
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        UNROLL for (int i = 0; i < 4; ++i) {
            const uint2 two = in[(first + i * 32) * (D / 4) + piece * 4 + c];
            const float4 x = make_float4(to_float(two.x), to_float(two.x >> 16), to_float(two.y), to_float(two.y >> 16));
            sum.x += x.x; sum.y += x.y; sum.z += x.z; sum.w += x.w;
            v[i][c * 4] = x.x - center.x; v[i][c * 4 + 1] = x.y - center.y;
            v[i][c * 4 + 2] = x.z - center.z; v[i][c * 4 + 3] = x.w - center.w;
            UNROLL for (int k = 0; k < 4; ++k) high[i / 2] = fmaxf(high[i / 2], fabsf(v[i][c * 4 + k]));
        }
        UNROLL for (int i = 8; i < 32; i *= 2) {
            sum.x += __shfl_xor_sync(0xFFFFFFFFu, sum.x, i); sum.y += __shfl_xor_sync(0xFFFFFFFFu, sum.y, i);
            sum.z += __shfl_xor_sync(0xFFFFFFFFu, sum.z, i); sum.w += __shfl_xor_sync(0xFFFFFFFFu, sum.w, i);
        }
        if (first % 4 == 0) sums[warp][piece * 4 + c] = sum;
    }
    UNROLL for (int h = 0; h < 2; ++h) {
        UNROLL for (int i = 1; i < 32; i *= 2) high[h] = fmaxf(high[h], __shfl_xor_sync(0xFFFFFFFFu, high[h], i));
        if (threadIdx.x % 32 == 0) highest[h][warp] = high[h];
    }
    __syncthreads();
    if (first == 0) {
        UNROLL for (int c = 0; c < 4; ++c) {
            float4 mean = make_float4(0.f, 0.f, 0.f, 0.f);
            UNROLL for (int i = 0; i < 8; ++i) {
                const float4 sum = sums[i][piece * 4 + c];
                mean.x += sum.x / 128.f; mean.y += sum.y / 128.f; mean.z += sum.z / 128.f; mean.w += sum.w / 128.f;
            }
            ((float4*)(out + 128 * D + 16))[piece * 4 + c] = mean;
        }
    }
    UNROLL for (int h = 0; h < 2; ++h) {
        UNROLL for (int i = 0; i < 8; ++i) high[h] = fmaxf(high[h], highest[h][i]);
        if (threadIdx.x == h) ((float2*)(out + 128 * D))[h] = make_float2(high[h] * (1.f / 127.f), 0.f);
        const float inverse = 127.f / high[h];
        UNROLL for (int i = 2 * h; i < 2 * h + 2; ++i) {
            unsigned r[4];
            UNROLL for (int c = 0; c < 4; ++c) {
                unsigned q[4];
                UNROLL for (int k = 0; k < 4; ++k) q[k] = __float_as_uint(fmaf(v[i][c * 4 + k], inverse, MAGIC));
                r[c] = bytes4(q);
            }
            *(uint4*)(out + place(first + i * 32, piece)) = make_uint4(r[0], r[1], r[2], r[3]);
        }
    }
}

// IN: tokens [batch, F * H * W, heads * D], ``apart`` elements from one to the next.
extern "C" __global__ void pack_values(const u16* __restrict__ IN, char* __restrict__ OUT, int stride, int heads,
                                       int tokens, int H, int W, int apart) {
    // blockIdx.x: a window, blockIdx.y: a head. A thread for each channel.
    const int channel = threadIdx.x, rows = H / 8, columns = W / 8, window = blockIdx.x;
    const u16* in = IN + (size_t)(blockIdx.y / heads) * tokens * apart + blockIdx.y % heads * D + channel;
    char* out = OUT + ((size_t)blockIdx.y * stride + window) * VALUE_BYTES;
    const int f = window / (rows * columns) * 2, y = window / columns % rows * 8, x = window % columns * 8;
    auto value = [&](int row) {
        const int token = ((f + row / 64) * H + y + row / 8 % 8) * W + x + row % 8;
        return to_float(in[(size_t)token * apart]);
    };
    float high = 1e-8f;
    for (int row = 0; row < 128; ++row) high = fmaxf(high, fabsf(value(row)));
    ((float*)(out + 128 * D))[channel] = high * (1.f / 127.f);
    const float inverse = 127.f / high;
    for (int piece = 0; piece < 8; ++piece) {
        unsigned r[4];
        UNROLL for (int j = 0; j < 4; ++j) {
            unsigned q[4];
            // Byte 4 j + b of a piece belongs to the key whose probability is byte b of lane j.
            UNROLL for (int b = 0; b < 4; ++b)
                q[b] = __float_as_uint(fmaf(value(piece * 16 + b / 2 * 8 + 2 * j + b % 2), inverse, MAGIC));
            r[j] = bytes4(q);
        }
        *(uint4*)(out + place(channel, piece)) = make_uint4(r[0], r[1], r[2], r[3]);
    }
}
"""

_ATTEND = _COMMON + r"""
#define SLOTS 3
#define WARPS 8

// A[16, 32] * B[32, 8]. The sums start at MAGIC_BITS: they are the bits of MAGIC + the product.
#define MULTIPLY(NAME, TYPE)                                                                            \
INLINE void NAME(int* sum, const unsigned* a, const unsigned* b, bool first) {                          \
    if (first)                                                                                          \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." TYPE ".s8.s32 "                           \
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"                        \
                     : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])                           \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(MAGIC_BITS)); \
    else                                                                                                \
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." TYPE ".s8.s32 "                           \
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"                            \
                     : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])                           \
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));               \
}
MULTIPLY(multiply_signed, "s8")
MULTIPLY(multiply_unsigned, "u8")
INLINE unsigned byte_sum(unsigned v, unsigned sum) {
    unsigned r;
    asm volatile("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(v), "r"(0x01010101), "r"(sum));
    return r;
}

// The products of two rows of queries (lane / 4 and 8 more) and 128 keys. With 16 keys to an
// element of ``sum``, lane j = lane % 4 has 2 j, 2 j + 1, 8 + 2 j and 9 + 2 j.
struct Scores {
    int sum[16][4];     // [8 keys][row][2]
    float scale[2][2];  // [row][64 keys]
    float top[2];       // the highest of the row
    int unit;           // which of the selected windows
};

// Q: [heads (of all batches), windows, 128, D]; K, V: [heads, key_windows, KEY_BYTES / VALUE_BYTES].
// COUNTS [masks, windows] and LIST [masks, windows, key_windows]: the selected windows of keys.
// OUT: tokens [batch, F * H * W, heads * D].
//
// One block of 8 warps stays on each processor and takes one window of queries after another. It
// goes through the selected windows of keys and values, of which the last three are in shared
// memory, in slot unit % 3. A warp has 16 queries. While the tensor core multiplies them by one
// window of keys, the warp does the softmax of the window before, whose values follow. The warps
// do not wait for each other at barriers, but for how many of them have copied or read a slot.
extern "C" __global__ void __launch_bounds__(WARPS * 32)
attend(const u16* __restrict__ Q, const char* __restrict__ K, const char* __restrict__ V, const int* __restrict__ COUNTS,
       const int* __restrict__ LIST, int* NEXT, u16* __restrict__ OUT, int windows, int key_windows, int all_heads,
       int mask_step, float softmax_scale, int heads, int H, int W) {
    extern __shared__ __align__(128) char shared[];
    float* value_scales = (float*)(shared + SLOTS * 2 * 128 * D);  // [SLOTS][D]
    float* key_scales = value_scales + SLOTS * D;                  // [SLOTS][4]
    int* item_ = (int*)(key_scales + SLOTS * 4);
    int* keys_in = item_ + 1, *values_in = keys_in + SLOTS;        // how many warps' copies have arrived, for each slot
    int* keys_read = values_in + SLOTS, *values_read = keys_read + SLOTS;
    const unsigned keys_at = shared_address(shared), values_at = keys_at + SLOTS * 128 * D;
    const unsigned value_scales_at = shared_address(value_scales), key_scales_at = shared_address(key_scales);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3;
    const unsigned mine = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1);  // for load_matrix: 16 rows, 32 bytes
    const int row = warp * 16 + (lane >> 2);
    const int rows = H / 8, columns = W / 8, spatial = rows * columns, times = windows / spatial;
    auto mark = [&](int* counters, int unit) {
        __threadfence_block();
        if (lane == 0) atomicAdd(counters + unit % SLOTS, 1);
    };
    auto wait_for = [&](const int* counters, int unit) {
        if (unit >= 0) while (((const volatile int*)counters)[unit % SLOTS] < WARPS * (unit / SLOTS + 1)) {}
        __threadfence_block();
    };
    for (;;) {
        if (tid == 0) {
            *item_ = atomicAdd(NEXT, 1);
            for (int i = 0; i < 4 * SLOTS; ++i) keys_in[i] = 0;
        }
        __syncthreads();
        const int item = *item_;
        if (item >= windows * all_heads) break;
        // The windows of the same place, which see the same keys, follow each other.
        const int head = item / windows, order = item % windows;
        const int window = order % times * spatial + order / times;
        const size_t line = (size_t)(head * mask_step) * windows + window;
        const int count = COUNTS[line];
        const int* list = LIST + line * key_windows;
        const char* k_from = K + (size_t)head * key_windows * KEY_BYTES;
        const char* v_from = V + (size_t)head * key_windows * VALUE_BYTES;
        auto load_keys = [&](int unit, int which) {
            const char* from = k_from + (size_t)which * KEY_BYTES;
            UNROLL for (int i = 0; i < 4; ++i)
                copy16(keys_at + unit % SLOTS * (128 * D) + tid * 16 + i * 4096, from + tid * 16 + i * 4096);
            if (tid == 0) copy16(key_scales_at + unit % SLOTS * 16, from + 128 * D);
        };
        auto load_values = [&](int unit, int which) {
            const char* from = v_from + (size_t)which * VALUE_BYTES;
            UNROLL for (int i = 0; i < 4; ++i)
                copy16(values_at + unit % SLOTS * (128 * D) + tid * 16 + i * 4096, from + tid * 16 + i * 4096);
            if (lane == tid) copy16(value_scales_at + unit % SLOTS * (D * 4) + tid * 16, from + 128 * D + tid * 16);
        };
        int current = count ? list[0] : 0, coming = count > 1 ? list[1] : 0;
        if (count) load_keys(0, current);
        asm volatile("cp.async.commit_group;");

        // The queries stay in registers: INT8, a scale for each row.
        unsigned a[4][4];
        float q_scale[2];
        {
            const u16* from = Q + ((size_t)head * windows + window) * (128 * D);
            uint2 given[4][4];
            float high[2] = {1e-8f, 1e-8f};
            UNROLL for (int part = 0; part < 4; ++part) UNROLL for (int i = 0; i < 4; ++i) {
                const uint2 v = *(const uint2*)(from + (row + (i & 1) * 8) * D + part * 32 + (i >> 1) * 16 + j * 4);
                given[part][i] = v;
                high[i & 1] = fmaxf(high[i & 1], fmaxf(fmaxf(fabsf(to_float(v.x)), fabsf(to_float(v.x >> 16))),
                                                       fmaxf(fabsf(to_float(v.y)), fabsf(to_float(v.y >> 16)))));
            }
            UNROLL for (int h = 0; h < 2; ++h) {
                high[h] = over_row(high[h]);
                q_scale[h] = high[h] * (1.f / 127.f) * softmax_scale;
            }
            UNROLL for (int part = 0; part < 4; ++part) UNROLL for (int i = 0; i < 4; ++i) {
                const float inverse = 127.f / high[i & 1];
                const uint2 v = given[part][i];
                const unsigned q[4] = {
                    __float_as_uint(fmaf(to_float(v.x), inverse, MAGIC)), __float_as_uint(fmaf(to_float(v.x >> 16), inverse, MAGIC)),
                    __float_as_uint(fmaf(to_float(v.y), inverse, MAGIC)), __float_as_uint(fmaf(to_float(v.y >> 16), inverse, MAGIC))};
                a[part][i] = bytes4(q);
            }
        }
        // The weighted sums of the values and the sums of the weights, relative to 2^base.
        float total[16][4], weight[2] = {0.f, 0.f}, base[2] = {0.f, 0.f};
        UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0.f;

        auto multiply_keys = [&](Scores& to, int q) {
            const unsigned from = keys_at + to.unit % SLOTS * (128 * D) + mine + q * 2048;
            UNROLL for (int part = 0; part < 4; ++part) {
                unsigned b[4];
                load_matrix(from ^ (part << 5), b);
                multiply_signed(to.sum[2 * q], a[part], b, part == 0);
                multiply_signed(to.sum[2 * q + 1], a[part], b + 2, part == 0);
            }
        };
        float high[2][2];
        auto highest = [&](const Scores& of, int q) {
            UNROLL for (int h = 0; h < 2; ++h) UNROLL for (int i = 0; i < 4; ++i)
                high[h][q / 4] = fmaxf(high[h][q / 4], __int_as_float(of.sum[2 * q + i / 2][2 * h + i % 2]));
        };
        // The softmax takes MAGIC * scale + top from the products' bits times the scale, and a weight
        // above 255 would start again at 0. That sum is exact, as the scale has 21 bits and top is
        // the next multiple of ``grid``, a power of two that both halves' sums can express.
        auto scale = [&](Scores& to) {
            UNROLL for (int h = 0; h < 2; ++h) {
                UNROLL for (int k = 0; k < 2; ++k)
                    to.scale[h][k] = __uint_as_float(__float_as_uint(key_scales[to.unit % SLOTS * 4 + k * 2] * q_scale[h]) & ~7u);
                const float top = over_row(fmaxf((high[h][0] - MAGIC) * to.scale[h][0], (high[h][1] - MAGIC) * to.scale[h][1]));
                const unsigned grid = (__float_as_uint(MAGIC * fmaxf(to.scale[h][0], to.scale[h][1])) & 0x7F800000) - (22 << 23);
                to.top[h] = ceilf(top * __uint_as_float(0x7F000000 - grid)) * __uint_as_float(grid);
            }
        };
        unsigned p[2][8], sums[2];  // 255 * 2^(score - top)
        auto softmax = [&](const Scores& of, int c) {
            UNROLL for (int h = 0; h < 2; ++h) {
                const float scale = of.scale[h][c / 4], offset = fmaf(-MAGIC, scale, -of.top[h]);
                unsigned q[4];
                UNROLL for (int b = 0; b < 4; ++b)
                    q[b] = __float_as_uint(fmaf(exp2_(fmaf(__int_as_float(of.sum[2 * c + b / 2][2 * h + b % 2]), scale, offset)), 255.f, MAGIC));
                p[h][c] = bytes4(q);
                sums[h] = byte_sum(p[h][c], c ? sums[h] : 0);
            }
        };
        auto multiply_values = [&](const Scores& of) {
            float beta[2];
            UNROLL for (int h = 0; h < 2; ++h) {
                if (of.unit == 0) base[h] = of.top[h];
                if (of.top[h] - base[h] > 60.f) {  // before the sums overflow
                    const float down = exp2_(base[h] - of.top[h]);
                    weight[h] *= down;
                    UNROLL for (int n = 0; n < 16; ++n) { total[n][2 * h] *= down; total[n][2 * h + 1] *= down; }
                    base[h] = of.top[h];
                }
                beta[h] = exp2_(of.top[h] - base[h]);
                weight[h] = fmaf(beta[h], (float)sums[h], weight[h]);
            }
            const unsigned from = values_at + of.unit % SLOTS * (128 * D) + mine;
            const float* scales = value_scales + of.unit % SLOTS * D + j * 2;
            int products[8][2][4];
            auto add = [&](int q) {
                UNROLL for (int n = 0; n < 2; ++n) {
                    const float2 s = *(const float2*)(scales + (2 * q + n) * 8);
                    UNROLL for (int h = 0; h < 2; ++h) {
                        float* to = total[2 * q + n] + 2 * h;
                        to[0] = fmaf(fmaf(__int_as_float(products[q][n][2 * h]), s.x, -MAGIC * s.x), beta[h], to[0]);
                        to[1] = fmaf(fmaf(__int_as_float(products[q][n][2 * h + 1]), s.y, -MAGIC * s.y), beta[h], to[1]);
                    }
                }
            };
            UNROLL for (int q = 0; q < 8; ++q) {
                UNROLL for (int part = 0; part < 4; ++part) {
                    unsigned b[4];
                    const unsigned w[4] = {p[0][2 * part], p[1][2 * part], p[0][2 * part + 1], p[1][2 * part + 1]};
                    load_matrix((from ^ (part << 5)) + q * 2048, b);
                    multiply_unsigned(products[q][0], w, b, part == 0);
                    multiply_unsigned(products[q][1], w, b + 2, part == 0);
                }
                if (q) add(q - 1);
            }
            add(7);
        };
        // Copy the keys of the next window and the values of this one, then wait for this one's keys.
        auto begin = [&](Scores& now, int unit) {
            now.unit = unit;
            if (unit + 1 < count) { wait_for(keys_read, unit + 1 - SLOTS); load_keys(unit + 1, coming); }
            wait_for(values_read, unit - SLOTS);
            load_values(unit, current);
            asm volatile("cp.async.commit_group;");
            current = coming;
            if (unit + 2 < count) coming = list[unit + 2];
            wait_for(keys_in, unit);
            UNROLL for (int h = 0; h < 2; ++h) high[h][0] = high[h][1] = 0.f;
        };
        auto end = [&](Scores& now) {
            scale(now);
            mark(keys_read, now.unit);
            asm volatile("cp.async.wait_group 0;");
            mark(keys_in, now.unit + 1);
            mark(values_in, now.unit);
        };
        auto step = [&](int unit, Scores& now, const Scores& before) {
            begin(now, unit);
            UNROLL for (int q = 0; q < 8; ++q) {
                multiply_keys(now, q);
                softmax(before, q);
                if (q) highest(now, q - 1);
            }
            highest(now, 7);
            end(now);
            wait_for(values_in, before.unit);
            multiply_values(before);
            mark(values_read, before.unit);
        };
        auto finish = [&](const Scores& last) {
            UNROLL for (int c = 0; c < 8; ++c) softmax(last, c);
            wait_for(values_in, last.unit);
            multiply_values(last);
        };
        if (count) {
            Scores even, odd;
            asm volatile("cp.async.wait_group 0;");
            mark(keys_in, 0);
            begin(even, 0);
            UNROLL for (int q = 0; q < 8; ++q) multiply_keys(even, q);
            UNROLL for (int q = 0; q < 8; ++q) highest(even, q);
            end(even);
            for (int unit = 1;; ) {
                if (unit == count) { finish(even); break; }
                step(unit++, odd, even);
                if (unit == count) { finish(odd); break; }
                step(unit++, even, odd);
            }
        }
        // The rows, at their tokens' places. Without any keys: zeros.
        UNROLL for (int h = 0; h < 2; ++h) {
            float all = weight[h];
            all += __shfl_xor_sync(0xFFFFFFFFu, all, 1);
            all += __shfl_xor_sync(0xFFFFFFFFu, all, 2);
            const float inverse = all > 0.f ? 1.f / all : 0.f;
            const int inner = row + 8 * h;
            const int f = window / spatial * 2 + inner / 64, y = window / columns % rows * 8 + inner / 8 % 8, x = window % columns * 8 + inner % 8;
            u16* out = OUT + ((size_t)(head / heads) * windows * 128 + (f * H + y) * W + x) * (heads * D) + head % heads * D + j * 2;
            UNROLL for (int n = 0; n < 16; ++n)
                *(unsigned*)(out + n * 8) = pair(total[n][2 * h] * inverse, total[n][2 * h + 1] * inverse);
        }
        __syncthreads();  // before the counters start again
    }
}
"""


@lru_cache(maxsize=None)
def _kernel(name: str, dtype: torch.dtype) -> NvrtcKernel:
    attend = name == "attend"
    options = [f"-DKEY_BYTES={KEY_BYTES}", f"-DVALUE_BYTES={VALUE_BYTES}",
               f"-DFP16={int(dtype == torch.float16)}"]
    return NvrtcKernel(_ATTEND if attend else _PACK, name, options, _SHARED if attend else 0,
                       "--attn-kernel int8_block_sparse")


def compile_kernels(dtype: torch.dtype) -> None:
    """At once: the first time takes seconds, later NVRTC finds them on disk."""
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda name: _kernel(name, dtype), ("pack_keys", "pack_values", "attend")))


def pack_keys(windows: torch.Tensor, center: torch.Tensor, out: torch.Tensor) -> None:
    """``windows``: [B, H, windows, 128, 128], contiguous; ``center``: FP32 [B, H, 128];
    ``out``: UINT8 [B, H, windows, KEY_BYTES], whose heads may be apart."""
    batch, heads, count = windows.shape[:3]
    _kernel("pack_keys", windows.dtype).launch((count, batch * heads), 256, (
        windows, center, out, count, out.stride(1) // KEY_BYTES))


def pack_values(tokens: torch.Tensor, token_shape: tuple[int, int, int], out: torch.Tensor) -> None:
    """``tokens``: [B, F * H * W, heads * 128], whose rows may be apart; ``out``: UINT8
    [B, heads, windows, VALUE_BYTES], whose heads may be apart."""
    batch, heads, count = out.shape[:3]
    _, height, width = token_shape
    _kernel("pack_values", tokens.dtype).launch((count, batch * heads), 128, (
        tokens, out, out.stride(1) // VALUE_BYTES, heads, tokens.shape[1], height, width, tokens.stride(1)))


def key_means(keys: torch.Tensor) -> torch.Tensor:
    """FP32 [B, H, windows, 128]: the mean of each window's rows, as they were before packing."""
    return keys[..., KEY_BYTES - 4 * HEAD_DIM:].view(torch.float32)


def stream_int8_attention(
    q_windows: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    block_mask: torch.Tensor,
    token_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Queries [B, H, windows, 128, 128] with the RoPE applied, packed keys and values
    [B, H, key windows, ...]. Returns the tokens in order, [B, F * H * W, H * 128]."""
    return attend(_kernel("attend", q_windows.dtype), q_windows, keys, values, block_mask, token_shape)


def attend(kernel: NvrtcKernel, q_windows: torch.Tensor, keys: torch.Tensor, values: torch.Tensor,
           block_mask: torch.Tensor, token_shape: tuple[int, int, int]) -> torch.Tensor:
    """Launch an ``attend`` kernel, the one here or that of fp16.py."""
    batch, heads, windows = q_windows.shape[:3]
    key_windows = keys.shape[2]
    if tuple(block_mask.shape) != (batch, heads, windows, key_windows):
        raise ValueError(f"block_mask must have shape {(batch, heads, windows, key_windows)}, "
                         f"got {tuple(block_mask.shape)}")
    _, height, width = token_shape
    device = q_windows.device
    out = torch.empty((batch, windows * 128, heads * HEAD_DIM), dtype=q_windows.dtype, device=device)
    counts, order, mask_step = packed_mask(block_mask)
    items = torch.zeros(1, dtype=torch.int32, device=device)
    blocks = min(processors(device), windows * batch * heads)
    kernel.launch((blocks,), 256, (
        q_windows, keys, values, counts, order, items, out, windows, key_windows, batch * heads,
        mask_step, math.log2(math.e) / math.sqrt(HEAD_DIM), heads, height, width))
    return out


__all__ = ["C_COMMON", "HEAD_DIM", "KEY_BYTES", "VALUE_BYTES", "attend", "compile_kernels",
           "key_means", "pack_keys", "pack_values", "stream_int8_attention"]
