/* nlmeans_arm.c

   Copyright (c) 2003-2026 HandBrake Team
   This file is part of the HandBrake source code
   Homepage: <http://handbrake.fr/>.
   It may be used under the terms of the GNU General Public License v2.
   For full terms see the file COPYING file or visit http://www.gnu.org/licenses/gpl-2.0.html
 */

#if defined(__aarch64__)

#include <arm_neon.h>

#include "handbrake/handbrake.h"
#include "handbrake/nlmeans.h"

/*
 * NEON versions of the two NLMeans inner loops. They give the same output as
 * the C versions in templates/nlmeans_template.c when the C code is built with
 * fused multiply-add contraction, as clang does by default.
 *
 * The integral images use 32 bit elements for every depth up to 12 bit, which
 * is twice as wide per vector as the 64 bit ones of the C code. They rely on
 * modular arithmetic: intermediate values are allowed to wrap around, only the
 * patch sums are ever used, and even the largest one (15x15 patch at 12 bit,
 * 225 * 4095^2) fits in 32 bit.
 */

// Running sum of four squared differences, plus the row above
static inline uint32x4_t integral_step_u32(uint32x4_t      v,
                                           uint32x4_t      carry,
                                           const uint32_t *above,
                                           uint32_t       *out)
{
    const uint32x4_t zero = vdupq_n_u32(0);

    v = vaddq_u32(v, vextq_u32(zero, v, 3));
    v = vaddq_u32(v, vextq_u32(zero, v, 2));
    v = vaddq_u32(v, carry);
    vst1q_u32(out, vaddq_u32(v, vld1q_u32(above)));

    return vdupq_laneq_u32(v, 3);
}

static void build_integral_8_neon(void *integral,
                                  int   integral_stride,
                            const void *in_src,
                            const void *in_src_pre,
                            const void *in_compare,
                            const void *in_compare_pre,
                                  int   w,
                                  int   border,
                                  int   dst_w,
                                  int   dst_h,
                                  int   dx,
                                  int   dy,
                                  int   n)
{
    const int bw     = w + 2 * border;
    const int n_half = (n-1) / 2;
    const int width  = dst_w + n;

    const uint8_t *src_pre     = in_src_pre;
    const uint8_t *compare_pre = in_compare_pre;

    for (int y = 0; y < dst_h + n; y++)
    {
        const uint8_t *p1 = src_pre     + (y-n_half   )*bw - n_half;
        const uint8_t *p2 = compare_pre + (y-n_half+dy)*bw - n_half + dx;
        uint32_t *out = (uint32_t *)integral + y*integral_stride;
        // Above the first row lies the zeroed guard row of the integral image
        const uint32_t *above = out - integral_stride;

        uint32x4_t carry = vdupq_n_u32(0);
        int x = 0;
        for (; x + 16 <= width; x += 16)
        {
            const uint8x16_t diff  = vabdq_u8(vld1q_u8(p1 + x), vld1q_u8(p2 + x));
            const uint16x8_t sq_lo = vmull_u8(vget_low_u8(diff), vget_low_u8(diff));
            const uint16x8_t sq_hi = vmull_high_u8(diff, diff);

            carry = integral_step_u32(vmovl_u16(vget_low_u16(sq_lo)), carry, above + x,      out + x);
            carry = integral_step_u32(vmovl_high_u16(sq_lo),          carry, above + x + 4,  out + x + 4);
            carry = integral_step_u32(vmovl_u16(vget_low_u16(sq_hi)), carry, above + x + 8,  out + x + 8);
            carry = integral_step_u32(vmovl_high_u16(sq_hi),          carry, above + x + 12, out + x + 12);
        }

        uint32_t sum = vgetq_lane_u32(carry, 0);
        for (; x < width; x++)
        {
            const int diff = p1[x] - p2[x];
            sum   += diff * diff;
            out[x] = sum + above[x];
        }
    }
}

static void build_integral_16_neon(void *integral,
                                   int   integral_stride,
                             const void *in_src,
                             const void *in_src_pre,
                             const void *in_compare,
                             const void *in_compare_pre,
                                   int   w,
                                   int   border,
                                   int   dst_w,
                                   int   dst_h,
                                   int   dx,
                                   int   dy,
                                   int   n)
{
    const int bw     = w + 2 * border;
    const int n_half = (n-1) / 2;
    const int width  = dst_w + n;

    const uint16_t *src_pre     = in_src_pre;
    const uint16_t *compare_pre = in_compare_pre;

    for (int y = 0; y < dst_h + n; y++)
    {
        const uint16_t *p1 = src_pre     + (y-n_half   )*bw - n_half;
        const uint16_t *p2 = compare_pre + (y-n_half+dy)*bw - n_half + dx;
        uint32_t *out = (uint32_t *)integral + y*integral_stride;
        const uint32_t *above = out - integral_stride;

        uint32x4_t carry = vdupq_n_u32(0);
        int x = 0;
        for (; x + 8 <= width; x += 8)
        {
            const uint16x8_t diff = vabdq_u16(vld1q_u16(p1 + x), vld1q_u16(p2 + x));

            carry = integral_step_u32(vmull_u16(vget_low_u16(diff), vget_low_u16(diff)),
                                      carry, above + x, out + x);
            carry = integral_step_u32(vmull_high_u16(diff, diff),
                                      carry, above + x + 4, out + x + 4);
        }

        uint32_t sum = vgetq_lane_u32(carry, 0);
        for (; x < width; x++)
        {
            const int32_t diff = (int32_t)p1[x] - p2[x];
            sum   += (uint32_t)(diff * diff);
            out[x] = sum + above[x];
        }
    }
}

// Add four weighted pixels to the running sums. Pixels whose patch is too
// different are given the last table entry, whose weight is zero.
static inline void accumulate_4(struct PixelSum *sum,
                                uint32x4_t       valid,
                                uint32x4_t       index,
                                float32x4_t      pixels,
                                const float     *exptable)
{
    valid = vandq_u32(valid, vcltq_u32(index, vdupq_n_u32(NLMEANS_EXPSIZE)));
    index = vbslq_u32(valid, index, vdupq_n_u32(NLMEANS_EXPSIZE - 1));

    float32x4_t weight = vld1q_dup_f32(exptable + vgetq_lane_u32(index, 0));
    weight = vld1q_lane_f32(exptable + vgetq_lane_u32(index, 1), weight, 1);
    weight = vld1q_lane_f32(exptable + vgetq_lane_u32(index, 2), weight, 2);
    weight = vld1q_lane_f32(exptable + vgetq_lane_u32(index, 3), weight, 3);

    float32x4x2_t acc = vld2q_f32(&sum->weight_sum);
    acc.val[0] = vaddq_f32(acc.val[0], weight);
    acc.val[1] = vfmaq_f32(acc.val[1], weight, pixels);
    vst2q_f32(&sum->weight_sum, acc);
}

static void accumulate_row_8_neon(struct PixelSum *sum,
                                  const void      *integral_top,
                                  const void      *integral_bottom,
                                  const void      *in_compare,
                                  int              width,
                                  int              n,
                                  const float     *exptable,
                                  float            weight_fact_table,
                                  uint64_t         diff_max)
{
    const uint32_t *top     = integral_top;
    const uint32_t *bottom  = integral_bottom;
    const uint8_t  *compare = in_compare;

    const uint32x4_t max = vdupq_n_u32(diff_max > UINT32_MAX ? UINT32_MAX : (uint32_t)diff_max);

    int x = 0;
    for (; x + 8 <= width; x += 8)
    {
        const uint32x4_t diff_lo = vaddq_u32(vsubq_u32(vsubq_u32(vld1q_u32(bottom + x + n),
                                                                 vld1q_u32(bottom + x)),
                                                       vld1q_u32(top + x + n)),
                                             vld1q_u32(top + x));
        const uint32x4_t diff_hi = vaddq_u32(vsubq_u32(vsubq_u32(vld1q_u32(bottom + x + 4 + n),
                                                                 vld1q_u32(bottom + x + 4)),
                                                       vld1q_u32(top + x + 4 + n)),
                                             vld1q_u32(top + x + 4));

        const uint32x4_t valid_lo = vcltq_u32(diff_lo, max);
        const uint32x4_t valid_hi = vcltq_u32(diff_hi, max);
        // Leave early when none of the eight patches is similar enough
        if (vmaxvq_u32(vorrq_u32(valid_lo, valid_hi)) == 0)
        {
            continue;
        }

        const uint16x8_t pixels = vmovl_u8(vld1_u8(compare + x));

        accumulate_4(sum + x,
                     valid_lo,
                     vcvtq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(diff_lo), weight_fact_table)),
                     vcvtq_f32_u32(vmovl_u16(vget_low_u16(pixels))),
                     exptable);
        accumulate_4(sum + x + 4,
                     valid_hi,
                     vcvtq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(diff_hi), weight_fact_table)),
                     vcvtq_f32_u32(vmovl_high_u16(pixels)),
                     exptable);
    }

    for (; x < width; x++)
    {
        const uint32_t diff = bottom[x + n] - bottom[x] - top[x + n] + top[x];
        if (diff < diff_max)
        {
            const int diffidx = (int)(diff * weight_fact_table);
            if (diffidx < NLMEANS_EXPSIZE)
            {
                const float weight = exptable[diffidx];
                sum[x].weight_sum += weight;
                sum[x].pixel_sum  += weight * compare[x];
            }
        }
    }
}

static void accumulate_row_16_neon(struct PixelSum *sum,
                                   const void      *integral_top,
                                   const void      *integral_bottom,
                                   const void      *in_compare,
                                   int              width,
                                   int              n,
                                   const float     *exptable,
                                   float            weight_fact_table,
                                   uint64_t         diff_max)
{
    const uint32_t *top     = integral_top;
    const uint32_t *bottom  = integral_bottom;
    const uint16_t *compare = in_compare;

    const uint32x4_t max = vdupq_n_u32(diff_max > UINT32_MAX ? UINT32_MAX : (uint32_t)diff_max);

    int x = 0;
    for (; x + 8 <= width; x += 8)
    {
        const uint32x4_t diff_lo = vaddq_u32(vsubq_u32(vsubq_u32(vld1q_u32(bottom + x + n),
                                                                 vld1q_u32(bottom + x)),
                                                       vld1q_u32(top + x + n)),
                                             vld1q_u32(top + x));
        const uint32x4_t diff_hi = vaddq_u32(vsubq_u32(vsubq_u32(vld1q_u32(bottom + x + 4 + n),
                                                                 vld1q_u32(bottom + x + 4)),
                                                       vld1q_u32(top + x + 4 + n)),
                                             vld1q_u32(top + x + 4));

        const uint32x4_t valid_lo = vcltq_u32(diff_lo, max);
        const uint32x4_t valid_hi = vcltq_u32(diff_hi, max);
        // Leave early when none of the eight patches is similar enough
        if (vmaxvq_u32(vorrq_u32(valid_lo, valid_hi)) == 0)
        {
            continue;
        }

        const uint16x8_t pixels = vld1q_u16(compare + x);

        accumulate_4(sum + x,
                     valid_lo,
                     vcvtq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(diff_lo), weight_fact_table)),
                     vcvtq_f32_u32(vmovl_u16(vget_low_u16(pixels))),
                     exptable);
        accumulate_4(sum + x + 4,
                     valid_hi,
                     vcvtq_u32_f32(vmulq_n_f32(vcvtq_f32_u32(diff_hi), weight_fact_table)),
                     vcvtq_f32_u32(vmovl_high_u16(pixels)),
                     exptable);
    }

    for (; x < width; x++)
    {
        const uint32_t diff = bottom[x + n] - bottom[x] - top[x + n] + top[x];
        if (diff < diff_max)
        {
            const int diffidx = (int)(diff * weight_fact_table);
            if (diffidx < NLMEANS_EXPSIZE)
            {
                const float weight = exptable[diffidx];
                sum[x].weight_sum += weight;
                sum[x].pixel_sum  += weight * compare[x];
            }
        }
    }
}

void nlmeans_init_arm(NLMeansFunctions *functions,
                             const int  depth)
{
    // NEON is part of the baseline on AArch64, no runtime check is needed
    switch (depth)
    {
        case 8:
            functions->build_integral = build_integral_8_neon;
            functions->accumulate_row = accumulate_row_8_neon;
            break;
        case 10:
        case 12:
            functions->integral_size  = sizeof(uint32_t);
            functions->build_integral = build_integral_16_neon;
            functions->accumulate_row = accumulate_row_16_neon;
            break;
        default:
            // 16 bit patch sums don't fit in 32 bit, keep the C code
            return;
    }

    hb_log("NLMeans using NEON optimizations (depth %d)", depth);
}

#endif // __aarch64__
