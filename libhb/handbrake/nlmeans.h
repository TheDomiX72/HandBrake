/* nlmeans.h

   Copyright (c) 2013 Dirk Farin
   Copyright (c) 2003-2026 HandBrake Team
   This file is part of the HandBrake source code
   Homepage: <http://handbrake.fr/>.
   It may be used under the terms of the GNU General Public License v2.
   For full terms see the file COPYING file or visit http://www.gnu.org/licenses/gpl-2.0.html
 */

#ifndef HANDBRAKE_NLMEANS_H
#define HANDBRAKE_NLMEANS_H

#include <stdint.h>

#define NLMEANS_EXPSIZE     128

struct PixelSum
{
    float weight_sum;
    float pixel_sum;
};

typedef struct
{
    // Bytes per integral image element, as written by build_integral
    // and read by accumulate_row
    int integral_size;

    void (*build_integral)(void *integral,
                           int       integral_stride,
                     const void  *src,
                     const void  *src_pre,
                     const void  *compare,
                     const void  *compare_pre,
                           int    w,
                           int    border,
                           int    dst_w,
                           int    dst_h,
                           int    dx,
                           int    dy,
                           int    n);
    void (*accumulate_row)(struct PixelSum *sum,
                           const void      *integral_top,
                           const void      *integral_bottom,
                           const void      *compare,
                           int              width,
                           int              n,
                           const float     *exptable,
                           float            weight_fact_table,
                           uint64_t         diff_max);
} NLMeansFunctions;

void nlmeans_init_x86(NLMeansFunctions *functions,
                             const int  depth);
void nlmeans_init_arm(NLMeansFunctions *functions,
                             const int  depth);

#endif // HANDBRAKE_NLMEANS_H
