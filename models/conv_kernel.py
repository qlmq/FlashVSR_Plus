"""3x3 convolutions of one frame on the tensor cores, in INT8 or FP16.

cuDNN multiplies FP16 with FP32 sums. GeForce Ada GPUs multiply it with FP16 sums at twice
that rate, and INT8 with INT32 sums at four times. Used by the Tiny Decoder (--decoder-kernel)
and the LQ projection (--lq-proj-dtype). The layout and the scheduling come from the SeedVR
fork's seedvr_infer/kernels/conv.cu (Apache License 2.0).

FP16: the sum turns to FP32 after each position of the kernel and 64 channels, so the result is
as close to FP32's as cuDNN's.

INT8: every pixel has a scale for each 128 of its channels, and every output channel's weights
one for each frame, position and 128 channels, so that is what is summed in INT32. (One scale
for a whole tensor costs over 10 dB: a few channels and pixels are far larger than the rest.)
What a ReLU leaves is stored as UINT8 and uses all 256 values.

The kernel also does what follows a convolution, so that no value crosses GPU memory in FP16
on its way to the next one: the residual, the ReLU, and the bytes with their scales.
"""

from __future__ import annotations

import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import torch

from .nvrtc import NvrtcKernel, processors

GROUP = 128  # channels with one scale

_SOURCE = r"""
//   OUT[y, x, n] = act(BIAS[n] + ADDED[y, x, n] + the sum over FRAMES frames, 3x3 pixels and C
//                      channels of the products pixel * weight)
//
// REACH 2 is a transposed convolution with 4x4 weights and a stride of 2: every pixel makes 2x2
// pixels of the output, each from 2x2 pixels of the input and with weights of its own.
//
// A block keeps a tile of the frame's pixels, 128 bytes of each, in shared memory and takes all
// positions of the kernel from it. There is one block per SM, which goes through many tiles;
// while it multiplies, what the next steps need is on its way from GPU memory, and the first
// products of a step wait for nothing: they are read during the last ones of the step before.
//
// The build gives C and N (channels in and out), FRAMES, REACH, TILE_Y (lines of a tile, of 16
// pixels each), BN (output channels per tile), MT and NT (lines and groups of 8 channels per
// warp), HALF (FP16 in, else bytes), IN ("u8" or "s8", the type of bytes in), BYTES (bytes out,
// else FP16), NEGATIVE (bytes out have a sign), ADD (0, or ADDED's type: 1 like OUT but without
// a sign, 2 bytes with one), RELU, REPLICATE (what is outside the frame: its edge, or zeros)
// and PLANAR (OUT [N, PLANE], only the first 3 channels).
typedef unsigned short u16;

#define UP (REACH == 2)
#define PARTS (UP ? 4 : 1)                // pixels of the output for each of the input
#define POSITIONS (REACH * REACH)
#define LINE_X (16 + REACH - 1)           // of a tile's input pixels
#define LINE_Y (TILE_Y + REACH - 1)
#define ROWS (LINE_X * LINE_Y)
#define DEPTH 128                         // bytes of a pixel in shared memory at a time
#define PIECES (DEPTH / 16)               // 16 bytes each, what a thread copies at once
#if HALF
#define PIXEL (2 * C)                     // bytes
#define SUM 2                             // registers of 16x8 products' sums over four lanes
#define STEP_BYTES (BN * DEPTH)           // weights
#else
#define PIXEL C
#define SUM 4
#define STEP_BYTES (BN * DEPTH + 2 * BN)  // weights and their scales * 4096, FP16
#endif
#define CHUNKS (PIXEL / DEPTH)
#define TURNS (FRAMES * CHUNKS)           // tiles of input pixels for a tile of the output
#define STEPS (POSITIONS * TURNS)
#define PASSES (PARTS * N / BN)
#define WARPS_M (TILE_Y / MT)
#define WARPS_N (BN / (8 * NT))
#define THREADS (32 * WARPS_M * WARPS_N)
#define LINE_ROUNDS ((LINE_Y + 1) / 2)    // a round: THREADS copies of 16 bytes
#define ROUNDS (LINE_ROUNDS + (LINE_Y * (REACH - 1) + 31) / 32)
#define ROUNDS_AT_ONCE ((ROUNDS + POSITIONS - 2) / (POSITIONS - 1))
static_assert(ROUNDS_AT_ONCE < DEPTH / 32, "a step's pixels are waited for at its last part");
#define SCALES ((ROWS + THREADS - 1) / THREADS)  // that a thread loads
#define MAGIC 12582912.f                  // 1.5 * 2^23
#define MAGIC_BITS 0x4B400000
#define INLINE __device__ __forceinline__
#define UNROLL _Pragma("unroll")

INLINE unsigned shared_address(const void* p) {
    unsigned address;
    asm volatile("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(address) : "l"(p));
    return address;
}

// Where a row's 16-byte piece lies: the rows that one ldmatrix reads must be in different banks.
INLINE unsigned place(int row, int piece) { return row * DEPTH + ((piece ^ (row & 7)) << 4); }

INLINE void copy16(unsigned to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(to), "l"(from));
}

INLINE void load_matrix(unsigned address, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}

// Sums of 16x8 products of 32 bytes. In INT8 the first ones of a step start from the bits of the
// FP32 number MAGIC: adding an integer below 2^22 to them gives the bits of MAGIC + integer, so
// the sum needs no conversion. (128 channels stay below 2^22: 128 * 255 * 127.)
INLINE void multiply(int* sum, const unsigned* a, const unsigned* b, bool first) {
#if HALF  // pairs of FP16
    if (first) sum[0] = sum[1] = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(sum[0]), "+r"(sum[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    if (first)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." IN ".s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                     : "=r"(sum[0]), "=r"(sum[1]), "=r"(sum[2]), "=r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(MAGIC_BITS));
    else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32." IN ".s8.s32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

INLINE float from_half(u16 v) {
    float r;
    asm volatile("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(v));
    return r;
}

INLINE unsigned half_pair(float low, float high) {
    unsigned r;
    asm volatile("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(high), "f"(low));
    return r;
}

INLINE float reciprocal(float v) {
    float r;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}

// Among four neighbouring lanes: lane i's j-th pair of bytes <-> lane j's i-th.
INLINE void transpose(unsigned& r0, unsigned& r1, int lane) {
    const unsigned got = __shfl_xor_sync(0xFFFFFFFFu, lane & 2 ? r0 : r1, 2);
    if (lane & 2) r0 = got; else r1 = got;
    const unsigned pairs = __shfl_xor_sync(0xFFFFFFFFu, lane & 1 ? (r0 & 0xFFFFu) | (r1 << 16)
                                                                 : (r0 >> 16) | (r1 & 0xFFFF0000u), 1);
    if (lane & 1) {
        r0 = (pairs & 0xFFFFu) | (r0 & 0xFFFF0000u);
        r1 = (pairs >> 16) | (r1 & 0xFFFF0000u);
    } else {
        r0 = (r0 & 0xFFFFu) | (pairs << 16);
        r1 = (r1 & 0xFFFFu) | (pairs & 0xFFFF0000u);
    }
}

INLINE float byte_value(unsigned bytes, int i) {
    const unsigned v = bytes >> (8 * i);
#if ADD == 2
    return (float)(signed char)v;
#else
    return __uint_as_float((v & 255u) | 0x4B000000u) - 8388608.f;
#endif
}

// P0 ... P3 [H, W, PIXEL]: the frames; S0 ... S3 [CHUNKS, H, W]: their scales.
// WEIGHTS [PASSES, STEPS, STEP_BYTES], in the order of use, each row's pieces as place() puts them.
// ADDED, OUT and their scales are frames like these, of the output's type and size.
// Lines FROM ... TO - 1 of the input's size are done.
extern "C" __global__ void __launch_bounds__(THREADS)
convolve(const char* __restrict__ P0, const char* __restrict__ P1, const char* __restrict__ P2, const char* __restrict__ P3,
         const u16* __restrict__ S0, const u16* __restrict__ S1, const u16* __restrict__ S2, const u16* __restrict__ S3,
         const char* __restrict__ WEIGHTS, const float* __restrict__ BIAS,
         const char* __restrict__ ADDED, const u16* __restrict__ ADDED_SCALES,
         char* __restrict__ OUT, u16* __restrict__ OUT_SCALES,
         int H, int W, int FROM, int TO, int PLANE, int tiles, int per_block) {
    extern __shared__ __align__(128) char shared[];
    char* pixels = shared;                                                     // [2][ROWS][DEPTH]
    char* weights = pixels + 2 * ROWS * DEPTH;                                 // [2][BN][DEPTH]
    float* highest = (float*)(weights + 2 * BN * DEPTH);                       // [16 * TILE_Y][WARPS_N], for bytes out
    u16* weight_scales = (u16*)(highest + (BYTES ? 16 * TILE_Y * WARPS_N : 0));  // [2][BN], for bytes in, and
    u16* scales = weight_scales + 2 * BN;                                      // [2][LINE_Y][LINE_X]
    const unsigned pixels_at = shared_address(pixels), weights_at = shared_address(weights);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp / WARPS_N, warp_n = warp % WARPS_N;
    const int tiles_x = (W + 15) / 16;
    const int OUT_W = W * (UP ? 2 : 1), OUT_FRAME = OUT_W * H * (UP ? 2 : 1);
    // An item is a tile of the output pixels and BN of its channels.
    int item = blockIdx.x * per_block;
    const int end = min(item + per_block, tiles * PASSES);
    if (item >= end) return;

    auto locate = [&](int i, int& top, int& left, int& pass) {
        const int tile = i / PASSES;
        pass = i % PASSES; top = FROM + tile / tiles_x * TILE_Y; left = tile % tiles_x * 16;
    };
#if UP
    #define DOWN(pass) ((pass) / (N / BN) / 2)   // which of the 2x2 output pixels
    #define RIGHT(pass) ((pass) / (N / BN) % 2)
#else
    #define DOWN(pass) 0
    #define RIGHT(pass) 0
#endif
    struct Turn {  // the input pixels of a turn, from line y and column x of the frame on
        const char* pixels;
        const u16* scales;
        int y, x;
    };
    auto turn_at = [&](int turn, int top, int left, int pass) {
        const int frame = turn / CHUNKS;
        const size_t chunk = turn % CHUNKS;
        return Turn{(frame == 0 ? P0 : frame == 1 ? P1 : frame == 2 ? P2 : P3) + chunk * DEPTH,
                    (frame == 0 ? S0 : frame == 1 ? S1 : frame == 2 ? S2 : S3) + chunk * H * W,
                    top - 1 + DOWN(pass), left - 1 + RIGHT(pass)};
    };
    // Which pixel of the frame is at line y and column x? False: none, its value is 0.
    const int bottom = min(H, TO + 1);  // the last tiles go further, where there may be no memory
    auto find = [&](int y, int x, size_t& pixel) {
#if REPLICATE
        pixel = (size_t)min(max(y, 0), H - 1) * W + min(max(x, 0), W - 1);
        return true;
#else
        pixel = (size_t)y * W + x;
        return (unsigned)y < (unsigned)bottom && (unsigned)x < (unsigned)W;
#endif
    };
    // Start copying some of them: two lines of 16 pixels at a time, and then the right border.
    const int piece = tid & 7;
    auto load_pixels = [&](const Turn& turn, int half, int round, bool on) {
        int dy, dx;
        if (round < LINE_ROUNDS) { dy = 2 * round + (tid >> 7); dx = tid >> 3 & 15; }
        else {
            const int i = (round - LINE_ROUNDS) * 32 + (tid >> 3);
            dy = i / (REACH - 1); dx = 16 + i % (REACH - 1);
        }
        if (!on || dy >= LINE_Y) return;
        const unsigned to = pixels_at + half * (ROWS * DEPTH) + place(dy * LINE_X + dx, piece);
        size_t pixel;
        if (find(turn.y + dy, turn.x + dx, pixel)) copy16(to, turn.pixels + pixel * PIXEL + piece * 16);
        else asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(to), "r"(0));
    };
    // Their scales are too small to be copied like that: loaded at a turn's first position, they
    // are stored at its last.
    u16 loaded[SCALES];
    auto load_scales = [&](const Turn& turn, bool on) {
        UNROLL for (int i = 0; i < SCALES; ++i) {
            const int row = i * THREADS + tid;
            size_t pixel;
            loaded[i] = on && row < ROWS && find(turn.y + row / LINE_X, turn.x + row % LINE_X, pixel) ? turn.scales[pixel] : 0;
        }
    };
    auto store_scales = [&](int half) {
        UNROLL for (int i = 0; i < SCALES; ++i) {
            const int row = i * THREADS + tid;
            if (row < ROWS) scales[half * ROWS + row] = loaded[i];
        }
    };
    auto load_weights = [&](const char* from, int half, bool on) {
        const unsigned to = weights_at + half * (BN * DEPTH) + tid * 16;
#if BN * PIECES < THREADS
        if (on && tid < BN * PIECES) copy16(to, from);
#else
        UNROLL for (int i = 0; i < BN * PIECES / THREADS; ++i)
            if (on) copy16(to + i * THREADS * 16, from + i * THREADS * 16);
#endif
        if (!HALF && on && tid < BN / 8)
            copy16(shared_address(weight_scales) + half * BN * 2 + tid * 16, from + BN * DEPTH);
    };

    int top, left, pass, next_top, next_left, next_pass;
    locate(item, next_top, next_left, next_pass);
    int half_p = 0, half_w = 0;  // which half of the shared memory the products read
    Turn next = turn_at(0, next_top, next_left, next_pass);
    for (int round = 0; round < ROUNDS; ++round) load_pixels(next, 0, round, true);
    if (!HALF) { load_scales(next, true); store_scales(0); }
    load_weights(WEIGHTS + (size_t)(next_pass * STEPS) * STEP_BYTES + tid * 16, 0, true);
    asm volatile("cp.async.commit_group;");

    const unsigned my_weights = place(warp_n * 8 * NT + (lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1);
    unsigned pixels_now[MT], weights_now, a[MT][4], b[NT][2];
    auto aim = [&](int position) {  // at the pixels and the weights of a step
        const int shift = position / REACH * LINE_X + position % REACH;
        weights_now = weights_at + half_w * (BN * DEPTH) + my_weights;
        UNROLL for (int m = 0; m < MT; ++m)
            pixels_now[m] = pixels_at + half_p * (ROWS * DEPTH) + place((warp_m * MT + m) * LINE_X + (lane & 15) + shift, lane >> 4);
    };
    auto load_a = [&](int m, int part) { load_matrix(pixels_now[m] ^ (part << 5), a[m]); };
    auto load_b = [&](int q, int part) {
        unsigned r[4];
        load_matrix((weights_now ^ (part << 5)) + q * 16 * DEPTH, r);
        b[2 * q][0] = r[0]; b[2 * q][1] = r[1]; b[2 * q + 1][0] = r[2]; b[2 * q + 1][1] = r[3];
    };
    float total[MT][NT][4], scale[MT][2], weight_scale[NT][2], offset[NT][2];
    int sum[MT][NT][SUM];  // pairs of FP16, or the bits of MAGIC + the sum
    UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < NT; ++n)
        UNROLL for (int i = 0; i < SUM; ++i) sum[m][n][i] = 0;
    auto accumulate = [&](int m) {
        UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 4; ++i) {
            float& to = total[m][n][i];
#if HALF
            to += from_half((unsigned)sum[m][n][i / 2] >> (i & 1) * 16);
#else
            const float v = __int_as_float(sum[m][n][i]);
            to = fmaf(fmaf(v, weight_scale[n][i & 1], offset[n][i & 1]), scale[m][i / 2], to);
#endif
        }
    };
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    aim(0);
    UNROLL for (int m = 0; m < MT; ++m) load_a(m, 0);
    UNROLL for (int q = 0; q < NT / 2; ++q) load_b(q, 0);
    const char* next_weights = WEIGHTS + (size_t)(next_pass * STEPS + 1) * STEP_BYTES + tid * 16;
    load_weights(next_weights, 1, true);
    asm volatile("cp.async.commit_group;");
    for (; item < end; ++item) {
        top = next_top; left = next_left; pass = next_pass;
        const bool more = item + 1 < end;
        if (more) locate(item + 1, next_top, next_left, next_pass);
        const int first_channel = pass % (N / BN) * BN + warp_n * 8 * NT;  // of the warp
        UNROLL for (int n = 0; n < NT; ++n) {
            const float2 v = *(const float2*)(BIAS + first_channel + n * 8 + (lane & 3) * 2);
            UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int i = 0; i < 4; ++i)
                total[m][n][i] = i & 1 ? v.y : v.x;
        }
        // With these the first step adds 0 for the step before it.
        UNROLL for (int n = 0; n < NT; ++n) {
            UNROLL for (int i = 0; i < 2; ++i) weight_scale[n][i] = offset[n][i] = 0.f;
            if (HALF) UNROLL for (int i = 0; i < SUM; ++i) sum[MT - 1][n][i] = 0;
        }
        UNROLL for (int i = 0; i < 2; ++i) scale[MT - 1][i] = 0.f;
        for (int k = 0; k < TURNS; ++k) {
            const bool inside = k + 1 < TURNS, load = inside || more;
            next = inside ? turn_at(k + 1, top, left, pass)
                          : turn_at(0, next_top, next_left, next_pass);
            _Pragma("unroll 1")
            for (int p = 0; p < POSITIONS; ++p) {
                const int step = k * POSITIONS + p, shift = p / REACH * LINE_X + p % REACH;
                if (!HALF && p == 0) load_scales(next, load);
                UNROLL
                for (int part = 0; part < DEPTH / 32; ++part) {
                    const bool last = part == DEPTH / 32 - 1;
                    if (last) {  // all of this step is in registers now
                        if (!HALF && p == POSITIONS - 1) store_scales(half_p ^ 1);
                        asm volatile("cp.async.commit_group;");
                        asm volatile("cp.async.wait_group 1;");  // all but the pixels of the next turn
                        __syncthreads();
                        half_w ^= 1;
                        if (p == POSITIONS - 1) half_p ^= 1;
                        aim(p == POSITIONS - 1 ? 0 : p + 1);
                        // For the step after the next one.
                        next_weights = step + 2 == STEPS ? WEIGHTS + (size_t)(next_pass * STEPS) * STEP_BYTES + tid * 16
                                                         : next_weights + STEP_BYTES;
                        load_weights(next_weights, half_w ^ 1, step + 2 < STEPS || more);
                        asm volatile("cp.async.commit_group;");
                    }
                    const int coming = last ? 0 : part + 1;
                    UNROLL for (int m = 0; m < MT; ++m) {
                        UNROLL for (int n = 0; n < NT; ++n) {
                            multiply(sum[m][n], a[m], b[n], part == 0);
                            if (m == MT - 1 && n % 2) load_b(n / 2, coming);
                        }
                        load_a(m, coming);
                        if (part == 0 && m == MT - 2) accumulate(MT - 1);  // of the step before
                        if (last && m > 0) accumulate(m - 1);
                        if (m == 1 && part < ROUNDS_AT_ONCE) {
                            const int round = p * ROUNDS_AT_ONCE + part;
                            load_pixels(next, half_p ^ 1, round, load && round < ROUNDS);
                        }
                    }
                    if (!HALF && part == 1) {  // for the sums of this step
                        UNROLL
                        for (int n = 0; n < NT; ++n) {
                            const int row = (warp_n * NT + n) * 8 + (lane & 3) * 2;
                            const unsigned v = *(const unsigned*)(weight_scales + half_w * BN + row);
                            UNROLL for (int i = 0; i < 2; ++i) {
                                weight_scale[n][i] = from_half(v >> 16 * i) * (1.f / 4096.f);
                                offset[n][i] = weight_scale[n][i] * -MAGIC;
                            }
                        }
                        UNROLL
                        for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h)
                            scale[m][h] = from_half(scales[half_p * ROWS + (warp_m * MT + m) * LINE_X + shift + h * 8 + (lane >> 2)]);
                    }
                }
            }
        }
        accumulate(MT - 1);

        // The tile's results. total[m][n][2 * h + i]: line m of the warp's, its pixel h * 8 + lane / 4,
        // channel n * 8 + lane % 4 * 2 + i of the warp's.
        const size_t group = first_channel / 128 * (size_t)OUT_FRAME;
        bool valid[MT][2];
        size_t at[MT][2];  // the pixel in the output frame
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            const int y = top + warp_m * MT + m, x = left + h * 8 + (lane >> 2);
            valid[m][h] = y < TO && x < W;
            at[m][h] = UP ? (size_t)(2 * y + DOWN(pass)) * OUT_W + 2 * x + RIGHT(pass) : (size_t)y * OUT_W + x;
        }
#if ADD
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
#if BYTES
            uint2 v = make_uint2(0, 0);
            float s = 0.f;
            if (valid[m][h]) {
                v = *(const uint2*)(ADDED + at[m][h] * N + first_channel + (lane & 3) * 8);
                s = from_half(ADDED_SCALES[group + at[m][h]]);
            }
            transpose(v.x, v.y, lane);
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 2; ++i) {
                float& to = total[m][n][h * 2 + i];
                to = fmaf(byte_value(n < 2 ? v.x : v.y, n % 2 * 2 + i), s, to);
            }
#else
            UNROLL for (int n = 0; n < NT; ++n) {
                const unsigned v = valid[m][h] ? *(const unsigned*)(ADDED + (at[m][h] * N + first_channel + n * 8 + (lane & 3) * 2) * 2) : 0;
                total[m][n][h * 2] += from_half(v & 0xFFFF);
                total[m][n][h * 2 + 1] += from_half(v >> 16);
            }
#endif
        }
#endif
#if RELU
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int n = 0; n < NT; ++n)
            UNROLL for (int i = 0; i < 4; ++i) total[m][n][i] = fmaxf(total[m][n][i], 0.f);
#endif
#if BYTES
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            float high = 0.f;
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 2; ++i)
                high = fmaxf(high, RELU ? total[m][n][h * 2 + i] : fabsf(total[m][n][h * 2 + i]));
            high = fmaxf(high, __shfl_xor_sync(0xFFFFFFFFu, high, 1));
            high = fmaxf(high, __shfl_xor_sync(0xFFFFFFFFu, high, 2));
            if (!(lane & 3))
                highest[((warp_m * MT + m) * 16 + h * 8 + (lane >> 2)) * WARPS_N + warp_n] = high;
        }
        __syncthreads();
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) {
            float high = 0.0157f;  // so that the scale is a normal FP16 number
            const float* mine = highest + ((warp_m * MT + m) * 16 + h * 8 + (lane >> 2)) * WARPS_N;
            UNROLL for (int i = 0; i < WARPS_N; ++i) high = fmaxf(high, mine[i]);
            const u16 s = half_pair(high * (NEGATIVE ? 1.f / 127.f : 1.f / 255.f), 0.f) & 0xFFFF;
            const float inverse = reciprocal(from_half(s));
            unsigned r[2] = {0, 0};
            UNROLL for (int n = 0; n < NT; ++n) UNROLL for (int i = 0; i < 2; ++i) {
                const unsigned q = __float_as_uint(fmaf(total[m][n][h * 2 + i], inverse, MAGIC)) & 255u;
                r[n / 2] |= q << (n % 2 * 16 + i * 8);
            }
            transpose(r[0], r[1], lane);
            if (valid[m][h]) {
                *(uint2*)(OUT + at[m][h] * N + first_channel + (lane & 3) * 8) = make_uint2(r[0], r[1]);
                if (warp_n == 0 && !(lane & 3)) OUT_SCALES[group + at[m][h]] = s;
            }
        }
        __syncthreads();  // before the next tile writes to ``highest``
#else
        UNROLL for (int m = 0; m < MT; ++m) UNROLL for (int h = 0; h < 2; ++h) if (valid[m][h])
            UNROLL for (int n = 0; n < NT; ++n) {
                const int channel = first_channel + n * 8 + (lane & 3) * 2;
                const unsigned pair = half_pair(total[m][n][h * 2], total[m][n][h * 2 + 1]);
#if PLANAR
                UNROLL for (int i = 0; i < 2; ++i) if (channel + i < 3)
                    ((u16*)OUT)[(size_t)(channel + i) * PLANE + at[m][h]] = (u16)(pair >> 16 * i);
#else
                *(unsigned*)(OUT + (at[m][h] * N + channel) * 2) = pair;
#endif
            }
#endif
    }
}
"""


class Frame:
    """A frame of features as the kernel reads and writes it, in one tensor of bytes.

    FP16 [height, width, channels]; or bytes [height, width, channels], and then the scales, FP16
    [channels / 128, height, width]. With ``lines`` (first, end) ``data`` holds only these.
    """

    def __init__(self, height: int, width: int, channels: int, half: bool, data: torch.Tensor,
                 lines: tuple[int, int] | None = None):
        first, end = lines or (0, height)
        if lines and channels > GROUP and not half:
            raise ValueError("the scales of a part of a frame are not in one piece")
        self.height, self.width = height, width
        self.data = data[:self.nbytes(end - first, width, channels, half)]
        # Where line 0 is, or would be.
        size, address = width * channels * (2 if half else 1), data.data_ptr()
        self.values = ctypes.c_void_p(address - first * size)
        self.scales = None if half else ctypes.c_void_p(address + (end - first) * size - first * width * 2)

    @staticmethod
    def nbytes(height: int, width: int, channels: int, half: bool) -> int:
        pixels = height * width
        return pixels * channels * 2 if half else pixels * (channels + channels // GROUP * 2)


def _in_order(weight: torch.Tensor, scale: torch.Tensor | None, block_n: int) -> torch.Tensor:
    """``weight`` [parts, N, frames, positions, C] (a quantized one with ``scale``, FP16 [..., C / 128])
    as the kernel reads it: by part, block of N, frame, 128 bytes and position."""
    parts, _, frames, positions, _ = weight.shape
    weight = weight.contiguous().view(torch.int8)
    weight = weight.view(parts, -1, block_n, frames, positions, weight.shape[4] // 128, 8, 16)
    weight = weight.permute(0, 1, 3, 5, 4, 2, 6, 7)
    row = torch.arange(block_n, device=weight.device)[:, None]
    piece = torch.arange(8, device=weight.device)[None] ^ (row & 7)
    weight = weight[..., row, piece, :].flatten(5)
    if scale is not None:
        scale = scale.view(parts, -1, block_n, frames, positions, scale.shape[4])
        scale = scale.permute(0, 1, 3, 5, 4, 2).contiguous().view(torch.int8)
        weight = torch.cat((weight, scale), 5)
    return weight.flatten(0, 1).flatten(1, 3).contiguous()


@lru_cache(maxsize=None)
def _kernel(options: tuple, shared: int) -> NvrtcKernel:
    defines = [f"-D{name}={value}" for name, value in options]
    return NvrtcKernel(_SOURCE, "convolve", defines, shared, "the convolution kernel")


class Convolution:
    """act(weight * frames + bias + added), from Frames to a Frame (or to planar FP16).

    ``weight``: FP32 [parts, N, frames, positions, C]; 1 part and 9 positions for a 3x3
    convolution, 4 and 4 for one that doubles the size (see ``upsampling``). ``given`` and
    ``out``: "f16", "u8" (nothing below 0: after a ReLU) or "s8"; or ``out="planar"``: FP16
    [channels, height, width], at most 3 channels. ``added``: None, or the type of a residual.
    ``low``: the input is what the frames hold - ``low`` (only with ``replicate``).
    """

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, *, given: str, out: str,
                 relu: bool = False, added: str | None = None, replicate: bool = False, low: float = 0.0):
        half, as_bytes, planar = given == "f16", out in ("u8", "s8"), out == "planar"
        channels = weight.shape[1]
        if bias is None:
            bias = weight.new_zeros(channels)
        unit = GROUP // 2 if half else GROUP
        weight = torch.nn.functional.pad(weight, (0, -weight.shape[4] % unit))
        if planar:
            weight = torch.nn.functional.pad(weight, (0, 0) * 3 + (0, 16 - channels))
            bias = torch.nn.functional.pad(bias, (0, 16 - channels))
            channels = 16
        parts, _, frames, positions, depth = weight.shape
        reach = 3 if positions == 9 else 2
        # A byte's scale is that of 128 channels, so a block makes them all.
        self.block_n, self.tile, warp_m, warp_n = (16, 16, 2, 2) if planar else (GROUP, 8, 4, 4)
        if channels % self.block_n or depth % unit:
            raise ValueError("unsupported convolution")
        self.passes = parts * channels // self.block_n
        if half:
            self.weight = _in_order(weight.half(), None, self.block_n)
        else:
            weight = weight.unflatten(4, (-1, GROUP))
            scale = (weight.abs().amax(-1) * (4096 / 127)).clamp_(min=1e-4).half()
            weight = (weight / (scale.float() / 4096)[..., None]).round_().clamp_(-127, 127)
            self.weight = _in_order(weight.to(torch.int8).flatten(4), scale, self.block_n)
            if low:
                bias = bias - low * (weight.sum(-1) * (scale.float() / 4096)).sum((0, 2, 3, 4))
        self.bias = bias.contiguous()
        warps_n = self.block_n // (8 * warp_n)
        self.threads = 32 * (self.tile // warp_m) * warps_n
        rows = (self.tile + reach - 1) * (16 + reach - 1)
        self.shared = (2 * rows * 128 + 2 * self.block_n * 128
                       + (16 * self.tile * warps_n * 4 if as_bytes else 0)
                       + (0 if half else (2 * rows + 2 * self.block_n) * 2))
        self.options = tuple(dict(
            C=depth, N=channels, FRAMES=frames, REACH=reach, TILE_Y=self.tile, BN=self.block_n,
            MT=warp_m, NT=warp_n, HALF=int(half), IN='"s8"' if given == "s8" else '"u8"',
            BYTES=int(as_bytes), NEGATIVE=int(out == "s8"), ADD={None: 0, "s8": 2}.get(added, 1),
            RELU=int(relu), REPLICATE=int(replicate), PLANAR=int(planar)).items())

    def compile(self) -> None:
        _kernel(self.options, self.shared)

    def __call__(self, frames: list[Frame], out, added: Frame | None = None,
                 lines: tuple[int, int] | None = None, plane: int = 0) -> None:
        """``out``: a Frame, or for planar output a tensor whose channels are ``plane`` elements
        apart. ``lines`` (first, end): only what comes from these lines of the input."""
        height, width = frames[0].height, frames[0].width
        first, end = lines or (0, height)
        tiles = -(-(end - first) // self.tile) * -(-width // 16)
        items = tiles * self.passes
        blocks = min(processors(frames[0].data.device), items)
        nothing = [None] * (4 - len(frames))
        planar = isinstance(out, torch.Tensor)
        _kernel(self.options, self.shared).launch((blocks,), self.threads, (
            *(frame.values for frame in frames), *nothing, *(frame.scales for frame in frames), *nothing,
            self.weight, self.bias, added and added.values, added and added.scales,
            out if planar else out.values, None if planar else out.scales,
            height, width, first, end, plane, tiles, -(-items // blocks)))


def by_position(weight: torch.Tensor, frames: int = 1) -> torch.Tensor:
    """A Conv2d's weight [N, frames * C, 3, 3] for ``Convolution``."""
    return weight.unflatten(1, (frames, -1)).flatten(3).transpose(2, 3)[None]


def upsampling(grow: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The nearest 2x enlargement, the 1x1 convolution ``grow`` [C', C] and the 3x3 one ``weight``
    [N, C', 3, 3] as one convolution for ``Convolution``.

    An output pixel sees 3x3 of the enlarged pixels, which are 2x2 pixels of the input: which
    ones, and with what weights, depends on its place among the four that an input pixel makes.
    """
    weight = torch.einsum("nmyx,mc->ncyx", weight.double(), grow.double())
    parts = weight.new_zeros(4, weight.shape[0], 1, 4, weight.shape[1])
    for part in range(4):
        down, right = divmod(part, 2)
        for row in range(3):
            for column in range(3):
                y, x = (down + row - 1) // 2, (right + column - 1) // 2  # from the input pixel
                parts[part, :, 0, (y + 1 - down) * 2 + x + 1 - right] += weight[:, :, row, column]
    return parts.float()


def compile_all(convolutions) -> None:
    """At once: the first time a kernel takes half a second, later NVRTC finds it on disk."""
    unique = {(conv.options, conv.shared): conv for conv in convolutions}
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(Convolution.compile, unique.values()))


__all__ = ["Convolution", "Frame", "by_position", "compile_all", "upsampling"]
