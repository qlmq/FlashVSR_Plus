"""Stream attention in FP16 (``--attn-kernel fp16_block_sparse``), with the learned block mask.

The same as block_sparse (block_sparse_attn), for the FP16 DiT (``--dit-dtype fp16``): a window of
128 queries attends to the selected windows of 128 keys. block_sparse adds each product of the
tensor cores to an FP32 sum, which they do at half the speed. Here they add up 32 products (128 for
the weighted sums of the values) in FP16, and only those partial sums are added in FP32.

Relative error against FP32 on real Q, K and V: 0.0007 to 0.0016 (block_sparse in BF16, the
original: 0.0014 to 0.0018). 4K, a sparse layer: 372 ms (585 ms), a sliding one: 20.9 ms (36.5 ms).
"""

from __future__ import annotations

from functools import lru_cache

import torch

from ..nvrtc import NvrtcKernel
from .int8 import C_COMMON, attend

_SLOTS = 3
_SHARED = _SLOTS * (128 * 128 * 2) + 64

_ATTEND = C_COMMON + r"""
#define SLOTS 3
#define WARPS 8
#define WINDOW (128 * D * 2)    // bytes of a window of keys or values
#define KEY_STEPS 2             // products of 16 channels that are added in FP16
#define VALUE_STEPS 8           // the same for 16 keys

INLINE void load_transposed(unsigned address, unsigned* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(address));
}
// A[16, 16] * B[16, 8], all in pairs of FP16.
INLINE void multiply(unsigned* sum, const unsigned* a, const unsigned* b, bool first) {
    if (first) sum[0] = sum[1] = 0;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(sum[0]), "+r"(sum[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// Where 16 bytes of a row are. Shuffled, so that ldmatrix, which reads 8 rows at once, finds them
// in different banks of the shared memory.
INLINE unsigned place(int row, int piece) { return row * (D * 2) + ((piece ^ (row & 7)) << 4); }

// Q: [heads (of all batches), windows, 128, D]; K, V: [heads, key_windows, 128, D].
// COUNTS [masks, windows] and LIST [masks, windows, key_windows]: the selected windows of keys.
// OUT: tokens [batch, F * H * W, heads * D].
//
// One block of 8 warps stays on each processor and takes one window of queries after another. It
// goes through the selected windows of keys and values in turns: 2 u is for the keys of the u-th
// one, 2 u + 1 for its values. What turn t reads is in slot t % 3 of the shared memory; its copy
// starts in the middle of turn t - 2. The warps do not wait for each other at barriers, but for how
// many of them have copied or read a slot. A warp has 16 queries.
extern "C" __global__ void __launch_bounds__(WARPS * 32)
attend(const u16* __restrict__ Q, const char* __restrict__ K, const char* __restrict__ V, const int* __restrict__ COUNTS,
       const int* __restrict__ LIST, int* NEXT, u16* __restrict__ OUT, int windows, int key_windows, int all_heads,
       int mask_step, float softmax_scale, int heads, int H, int W) {
    extern __shared__ __align__(128) char shared[];
    int* item_ = (int*)(shared + SLOTS * WINDOW);
    int* arrived = item_ + 1, *used = arrived + SLOTS;  // by how many warps, for each slot
    const unsigned slots_at = shared_address(shared);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, j = lane & 3;
    const unsigned keys_from = place((lane & 7) + (lane >> 4) * 8, (lane >> 3) & 1);      // 16 keys, 16 channels
    const unsigned values_from = place((lane & 7) + (lane >> 3 & 1) * 8, (lane >> 4) & 1);  // the same, transposed
    const unsigned copies_to = place(tid >> 4, tid & 15);
    const int row = warp * 16 + (lane >> 2);
    const int rows = H / 8, columns = W / 8, spatial = rows * columns, times = windows / spatial;
    auto mark = [&](int* counters, int turn) {
        __threadfence_block();
        if (lane == 0) atomicAdd(counters + turn % SLOTS, 1);
    };
    auto wait_for = [&](const int* counters, int turn) {
        if (turn >= 0) while (((const volatile int*)counters)[turn % SLOTS] < WARPS * (turn / SLOTS + 1)) {}
        __threadfence_block();
    };
    for (;;) {
        if (tid == 0) {
            *item_ = atomicAdd(NEXT, 1);
            for (int i = 0; i < 2 * SLOTS; ++i) arrived[i] = 0;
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
        const char* k_from = K + (size_t)head * key_windows * WINDOW;
        const char* v_from = V + (size_t)head * key_windows * WINDOW;
        auto load = [&](int turn, const char* windows_from, int which) {
            const char* from = windows_from + (size_t)which * WINDOW + tid * 16;
            const unsigned to = slots_at + turn % SLOTS * WINDOW + copies_to;
            UNROLL for (int i = 0; i < 8; ++i) copy16(to + i * 4096, from + i * 4096);
            asm volatile("cp.async.commit_group;");
        };
        // The queries stay in registers.
        unsigned a[8][4];
        {
            const u16* from = Q + ((size_t)head * windows + window) * (128 * D);
            UNROLL for (int part = 0; part < 8; ++part) UNROLL for (int i = 0; i < 4; ++i)
                a[part][i] = *(const unsigned*)(from + (row + (i & 1) * 8) * D + part * 16 + (i >> 1) * 8 + j * 2);
        }
        // The weighted sums of the values and the sums of the weights, relative to 2^base.
        float total[16][4], weight[2] = {0.f, 0.f}, base[2] = {0.f, 0.f};
        UNROLL for (int n = 0; n < 16; ++n) UNROLL for (int i = 0; i < 4; ++i) total[n][i] = 0.f;

        // Two rows of queries (lane / 4 and 8 more) times 128 keys, 16 at a time, of which lane
        // j = lane % 4 has 2 j, 2 j + 1, 8 + 2 j and 9 + 2 j; and the highest of each row.
        float scores[16][4], top[2];
        auto multiply_keys = [&](unsigned from, int q) {
            unsigned sum[2][2];
            UNROLL for (int part = 0; part < 8; ++part) {
                unsigned b[4];
                load_matrix((from + q * 4096) ^ (part << 5), b);
                UNROLL for (int n = 0; n < 2; ++n) multiply(sum[n], a[part], b + 2 * n, part % KEY_STEPS == 0);
                if (part % KEY_STEPS == KEY_STEPS - 1) UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int i = 0; i < 4; ++i) {
                    const float v = to_float(sum[n][i / 2] >> (i & 1) * 16);
                    scores[2 * q + n][i] = part < KEY_STEPS ? v : scores[2 * q + n][i] + v;
                }
            }
        };
        unsigned p[8][4];  // 2^(score - top), as the first factor
        float sums[2];
        auto softmax = [&](int q) {
            UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int h = 0; h < 2; ++h) {
                const float x = exp2_(fmaf(scores[2 * q + n][2 * h], softmax_scale, -top[h]));
                const float y = exp2_(fmaf(scores[2 * q + n][2 * h + 1], softmax_scale, -top[h]));
                p[q][2 * n + h] = pair(x, y);
                sums[h] = (q || n ? sums[h] : 0.f) + x + y;
            }
        };
        // In the middle of a turn: what the next one reads has arrived; copy what the one after
        // that reads.
        int coming = count > 1 ? list[1] : 0;
        auto copy_ahead = [&](int unit, int turn, const char* windows_from) {
            asm volatile("cp.async.wait_group 0;");
            mark(arrived, turn + 1);
            if (unit + 1 < count) {
                wait_for(used, turn - 1);
                load(turn + 2, windows_from, coming);
                if (turn % 2 && unit + 2 < count) coming = list[unit + 2];
            }
        };
        if (count) {
            load(0, k_from, list[0]);
            load(1, v_from, list[0]);
            asm volatile("cp.async.wait_group 1;");
            mark(arrived, 0);
        }
        _Pragma("unroll 1")
        for (int unit = 0; unit < count; ++unit) {
            {
                const int turn = 2 * unit;
                wait_for(arrived, turn);
                const unsigned from = slots_at + turn % SLOTS * WINDOW + keys_from;
                float high[2] = {-1e30f, -1e30f};
                auto highest = [&](int q) {
                    UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int i = 0; i < 4; ++i)
                        high[i / 2] = fmaxf(high[i / 2], scores[2 * q + n][i]);
                };
                UNROLL for (int q = 0; q < 8; ++q) {
                    multiply_keys(from, q);
                    if (q) highest(q - 1);
                    if (q == 3) copy_ahead(unit, turn, k_from);
                }
                highest(7);
                UNROLL for (int h = 0; h < 2; ++h) top[h] = over_row(high[h]) * softmax_scale;
                mark(used, turn);
            }
            float beta[2];
            UNROLL for (int h = 0; h < 2; ++h) {
                if (unit == 0) base[h] = top[h];
                if (top[h] - base[h] > 60.f) {  // before the sums overflow
                    const float down = exp2_(base[h] - top[h]);
                    weight[h] *= down;
                    UNROLL for (int n = 0; n < 16; ++n) { total[n][2 * h] *= down; total[n][2 * h + 1] *= down; }
                    base[h] = top[h];
                }
                beta[h] = exp2_(top[h] - base[h]);
            }
            const int turn = 2 * unit + 1;
            wait_for(arrived, turn);
            const unsigned from = slots_at + turn % SLOTS * WINDOW + values_from;
            UNROLL for (int c = 0; c < 8; ++c) {  // 16 channels
                unsigned sum[2][2];
                UNROLL for (int part = 0; part < 8; ++part) {
                    unsigned b[4];
                    load_transposed((from ^ (c << 5)) + part * 4096, b);
                    if (c == 0) softmax(part);
                    UNROLL for (int n = 0; n < 2; ++n) multiply(sum[n], p[part], b + 2 * n, part % VALUE_STEPS == 0);
                    if (part % VALUE_STEPS == VALUE_STEPS - 1) UNROLL for (int n = 0; n < 2; ++n) UNROLL for (int i = 0; i < 4; ++i)
                        total[2 * c + n][i] = fmaf(to_float(sum[n][i / 2] >> (i & 1) * 16), beta[i / 2], total[2 * c + n][i]);
                }
                if (c == 0) UNROLL for (int h = 0; h < 2; ++h) weight[h] = fmaf(beta[h], sums[h], weight[h]);
                if (c == 3) copy_ahead(unit, turn, v_from);
            }
            mark(used, turn);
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
def _kernel() -> NvrtcKernel:
    return NvrtcKernel(_ATTEND, "attend", ["-DFP16=1"], _SHARED, "--attn-kernel fp16_block_sparse")


def compile_kernels() -> None:
    _kernel()


def stream_fp16_attention(
    q_windows: torch.Tensor,
    k_windows: torch.Tensor,
    v_windows: torch.Tensor,
    block_mask: torch.Tensor,
    token_shape: tuple[int, int, int],
) -> torch.Tensor:
    """FP16 windows [B, H, windows, 128, 128], the RoPE applied, contiguous. Returns the tokens in
    order, FP16 [B, F * H * W, H * 128]."""
    if not all(value.dtype == torch.float16 and value.is_contiguous()
               for value in (q_windows, k_windows, v_windows)):
        raise ValueError("fp16_block_sparse needs contiguous FP16 windows (--dit-dtype fp16)")
    return attend(_kernel(), q_windows, k_windows, v_windows, block_mask, token_shape)


__all__ = ["compile_kernels", "stream_fp16_attention"]
