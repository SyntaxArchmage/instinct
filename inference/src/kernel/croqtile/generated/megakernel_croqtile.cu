// Generated artifact by CroqTile (choreo) -- do not edit.
// Source: megakernel/megakernel_croqtile.co (sha256 bae2f0cc3dae637cc61120d16c5f2372498ba4beeca45c66de3d89761fff8117), assembled from megakernel/mk.co.in + ops/*.inc
// Command: MK_BLOCKS=456 MK_INSTALL=1 megakernel/build_co.sh   (choreo -es -t cute -arch=sm_90a)
// Post-generation repair (build_co.sh): choreo cooperative mode takes the address of an
// rvalue (&prog.data()) in its host wrapper, which does not compile. The wrapper is dropped
// and replaced by megakernel_launch below. Reapply after regeneration (the script does).

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "cutlass/arch/barrier.h"
#include "cutlass/cutlass.h"
#include <cutlass/arch/reg_reconfig.h>

#ifdef __CUDACC__
#pragma nv_diag_suppress 20054
#endif
// include the choreo header;
#define __CHOREO_ENABLE_CUDA_RUNTIME_ENV_CHECK__
#define __CHOREO_REQUIRED_GPU_DEVICE_SM__ 90
#include "choreo.h"
#include <cooperative_groups.h>
using namespace choreo;
__global__ void __choreo_device_megakernel(int64_t * prog, int64_t * seqs, unsigned char * wb, f16 * wh, float * wf, float * act, signed char * q8, float * st, int * tok, unsigned AN, unsigned NI, unsigned NS, unsigned QN, unsigned SN, unsigned TN, unsigned WB, unsigned WF, unsigned WH) {
  [[maybe_unused]] auto __choreo_device_megakernel__ring__ = nullptr;
  { // parallel-by: megakernel_croqtile.co:5.12
  __shared__ alignas(128) unsigned char anon_23[1792];
  // with-in: megakernel_croqtile.co:6.5
  {
    [[maybe_unused]] int __iv_pc = 0;
    // foreach: megakernel_croqtile.co:6.5
    for (int __iv_pc = 0; __iv_pc < NI; ++__iv_pc) {
      int64_t op = *((int64_t*)prog + (__iv_pc * 32));
      [[maybe_unused]] auto __choreo_vtid_x = threadIdx.x;
      // if-else: megakernel_croqtile.co:9.1
      if ((op == 0)) {
        int64_t w_off = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t tok_off = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t out_off = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t batch = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t width = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t units = width / static_cast<int64_t>(32);
        int64_t total = (batch * units);
        int warp = __choreo_vtid_x / 32;
        int lane = __choreo_vtid_x % 32;
        int64_t it = blockIdx.x * 4 + warp;
        // while: megakernel_croqtile.co:20.3
        while ((it < total)) {
          int64_t row = (it / units);
          int64_t unit = (it % units);
          int64_t token = static_cast<int64_t>(*((int*)tok + (tok_off + row)));
          int64_t boff = w_off + (units * token + unit) * static_cast<int64_t>(18);
          float d = choreo::f16_to_f32(*((f16*)wh + boff / static_cast<int64_t>(2)));
          int byte = static_cast<int>(*((unsigned char*)wb + (boff + static_cast<int64_t>(2) + lane % static_cast<int64_t>(16))));
          int q = (lane < 16 ? byte & 15 : byte >> 4);
          *((float*)act + ((out_off + row * width) + unit * static_cast<int64_t>(32) + lane)) = d * static_cast<float>((q - 8));
          it = it + static_cast<int64_t>(1824);
        } // end while: megakernel_croqtile.co:20.3
      } // end if-else: megakernel_croqtile.co:9.1
      // if-else: megakernel_croqtile.co:32.1
      if ((op == 1)) {
        int64_t n_x = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t n_w = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t n_gate = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t n_out = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t n_rows = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t n_width = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t n_xs = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t n_os = *((int64_t*)prog + (__iv_pc * 32) + 8);
        float n_eps = static_cast<float>(*((int64_t*)prog + (__iv_pc * 32) + 9)) * 9.99999996e-13f;
        int64_t n_kind = *((int64_t*)prog + (__iv_pc * 32) + 10);
        int64_t n_groups0 = *((int64_t*)prog + (__iv_pc * 32) + 11);
        int64_t n_xb = *((int64_t*)prog + (__iv_pc * 32) + 12);
        int64_t n_ob = *((int64_t*)prog + (__iv_pc * 32) + 13);
        int64_t n_groups = (n_groups0 > 0 ? n_groups0 : n_rows);
        float* n_red = (float*)(anon_23 + 0);
        int n_row = blockIdx.x;
        // while: megakernel_croqtile.co:49.3
        while ((n_row < n_rows)) {
          int64_t n_in = (n_row / n_groups * n_xb + n_row % n_groups * n_xs);
          int64_t n_ot = (n_ob * (n_row / n_groups) + n_os * (n_row % n_groups));
          float n_sum = 0.000000f;
          int n_d = __choreo_vtid_x;
          // while: megakernel_croqtile.co:54.5
          while ((n_d < n_width)) {
            float n_v = *((float*)act + (n_x + n_d + n_in));
            n_sum = n_sum + n_v * n_v;
            n_d = n_d + static_cast<int64_t>(128);
          } // end while: megakernel_croqtile.co:54.5
          *((float*)n_red + __choreo_vtid_x) = n_sum;
          __syncthreads();
          // if-else: megakernel_croqtile.co:61.5
          if ((__choreo_vtid_x < 64)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 64));
          } // end if-else: megakernel_croqtile.co:61.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:63.5
          if ((__choreo_vtid_x < 32)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 32));
          } // end if-else: megakernel_croqtile.co:63.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:65.5
          if ((__choreo_vtid_x < 16)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 16));
          } // end if-else: megakernel_croqtile.co:65.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:67.5
          if ((__choreo_vtid_x < 8)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 8));
          } // end if-else: megakernel_croqtile.co:67.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:69.5
          if ((__choreo_vtid_x < 4)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 4));
          } // end if-else: megakernel_croqtile.co:69.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:71.5
          if ((__choreo_vtid_x < 2)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 2));
          } // end if-else: megakernel_croqtile.co:71.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:73.5
          if ((__choreo_vtid_x < 1)) {
            *((float*)n_red + __choreo_vtid_x) = *((float*)n_red + __choreo_vtid_x) + *((float*)n_red + (__choreo_vtid_x + 1));
          } // end if-else: megakernel_croqtile.co:73.5
          __syncthreads();
          float n_total = *((float*)n_red);
          float n_mean = (n_kind == 1) ? n_total : n_total / static_cast<float>(n_width);
          float n_inv = choreo::nv_cute::numerics::rsqrt(n_mean + n_eps);
          int n_e = __choreo_vtid_x;
          // while: megakernel_croqtile.co:79.5
          while ((n_e < n_width)) {
            float n_y = *((float*)act + (n_x + n_e + n_in)) * n_inv;
            // if-else: megakernel_croqtile.co:81.7
            if ((n_w >= 0)) {
              n_y = n_y * *((float*)wf + (n_w / static_cast<int64_t>(4) + n_e));
            } // end if-else: megakernel_croqtile.co:81.7
            // if-else: megakernel_croqtile.co:82.7
            if ((n_kind == 2)) {
              float n_g = *((float*)act + (n_gate + n_row * n_width + n_e));
              n_y = n_y * (n_g / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * n_g)));
            } // end if-else: megakernel_croqtile.co:82.7
            *((float*)act + (n_out + n_e + n_ot)) = n_y;
            n_e = n_e + static_cast<int64_t>(128);
          } // end while: megakernel_croqtile.co:79.5
          __syncthreads();
          n_row = n_row + static_cast<int64_t>(456);
        } // end while: megakernel_croqtile.co:49.3
      } // end if-else: megakernel_croqtile.co:32.1
      // if-else: megakernel_croqtile.co:93.1
      if ((op == 2)) {
        int64_t q_x = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t q_out = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t q_scales = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t q_elements = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t q_blocks = q_elements / static_cast<int64_t>(32);
        int q_lane = __choreo_vtid_x % 32;
        float* q_red = (float*)(anon_23 + 0);
        int64_t q_blk = static_cast<int64_t>((blockIdx.x * 4 + __choreo_vtid_x / 32));
        // while: megakernel_croqtile.co:102.3
        while ((q_blk < q_blocks)) {
          float q_v = *((float*)act + (q_x + q_blk * static_cast<int64_t>(32) + q_lane));
          float q_a = choreo::nv_cute::numerics::fabs(q_v);
          float q_m = 0.000000f;
          q_m = (q_a > q_m) ? q_a : q_m;
          *((float*)q_red + __choreo_vtid_x) = q_m;
          __syncwarp();
          // if-else: megakernel_croqtile.co:109.5
          if ((q_lane < 16)) {
            float q_o = *((float*)q_red + (__choreo_vtid_x + 16));
            *((float*)q_red + __choreo_vtid_x) = q_o > *((float*)q_red + __choreo_vtid_x) ? q_o : *((float*)q_red + __choreo_vtid_x);
          } // end if-else: megakernel_croqtile.co:109.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:111.5
          if ((q_lane < 8)) {
            float q_o = *((float*)q_red + (__choreo_vtid_x + 8));
            *((float*)q_red + __choreo_vtid_x) = q_o > *((float*)q_red + __choreo_vtid_x) ? q_o : *((float*)q_red + __choreo_vtid_x);
          } // end if-else: megakernel_croqtile.co:111.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:113.5
          if ((q_lane < 4)) {
            float q_o = *((float*)q_red + (__choreo_vtid_x + 4));
            *((float*)q_red + __choreo_vtid_x) = q_o > *((float*)q_red + __choreo_vtid_x) ? q_o : *((float*)q_red + __choreo_vtid_x);
          } // end if-else: megakernel_croqtile.co:113.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:115.5
          if ((q_lane < 2)) {
            float q_o = *((float*)q_red + (__choreo_vtid_x + 2));
            *((float*)q_red + __choreo_vtid_x) = q_o > *((float*)q_red + __choreo_vtid_x) ? q_o : *((float*)q_red + __choreo_vtid_x);
          } // end if-else: megakernel_croqtile.co:115.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:117.5
          if ((q_lane < 1)) {
            float q_o = *((float*)q_red + (__choreo_vtid_x + 1));
            *((float*)q_red + __choreo_vtid_x) = q_o > *((float*)q_red + __choreo_vtid_x) ? q_o : *((float*)q_red + __choreo_vtid_x);
          } // end if-else: megakernel_croqtile.co:117.5
          __syncwarp();
          float q_max = *((float*)q_red + (__choreo_vtid_x - q_lane));
          float q_scale = q_max / 127.000000f;
          float q_inv = q_scale > 0.000000f ? 1.000000f / q_scale : 0.000000f;
          float q_p = q_v * q_inv;
          float q_r = q_p + 12582912.000000f - 12582912.000000f;
          // if-else: megakernel_croqtile.co:124.5
          if ((q_lane == 0)) {
            *((float*)act + (q_blk + q_scales)) = q_scale;
          } // end if-else: megakernel_croqtile.co:124.5
          *((signed char*)q8 + (q_out + q_blk * static_cast<int64_t>(32) + q_lane)) = static_cast<signed char>(static_cast<int>(q_r));
          __syncwarp();
          q_blk = q_blk + static_cast<int64_t>(1824);
        } // end while: megakernel_croqtile.co:102.3
      } // end if-else: megakernel_croqtile.co:93.1
      // if-else: megakernel_croqtile.co:130.1
      if ((op == 3)) {
        int64_t w_off = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t x_base = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t out_off = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t type = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t batch = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t in_dim = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t out_dim = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t epi = *((int64_t*)prog + (__iv_pc * 32) + 8);
        int64_t epi_off = *((int64_t*)prog + (__iv_pc * 32) + 9);
        int64_t bias_off = *((int64_t*)prog + (__iv_pc * 32) + 10);
        int64_t scale_off = *((int64_t*)prog + (__iv_pc * 32) + 11);
        int64_t xs_base = *((int64_t*)prog + (__iv_pc * 32) + 12);
        int warp = __choreo_vtid_x / 32;
        int lane = __choreo_vtid_x % 32;
        int64_t units32 = in_dim / static_cast<int64_t>(32);
        int64_t row_bytes = in_dim * static_cast<int64_t>(4);
        // if-else: megakernel_croqtile.co:147.3
        if ((type == 1)) {
          row_bytes = units32 * static_cast<int64_t>(18);
        } // end if-else: megakernel_croqtile.co:147.3
        // if-else: megakernel_croqtile.co:148.3
        if ((type == 2)) {
          row_bytes = units32 * static_cast<int64_t>(20);
        } // end if-else: megakernel_croqtile.co:148.3
        // if-else: megakernel_croqtile.co:149.3
        if ((type == 3)) {
          row_bytes = in_dim / static_cast<int64_t>(256) * static_cast<int64_t>(176);
        } // end if-else: megakernel_croqtile.co:149.3
        // if-else: megakernel_croqtile.co:150.3
        if ((type == 4)) {
          row_bytes = in_dim / static_cast<int64_t>(256) * static_cast<int64_t>(210);
        } // end if-else: megakernel_croqtile.co:150.3
        int64_t items = (batch * out_dim);
        float* red = (float*)(anon_23 + 0);
        int64_t it = blockIdx.x * 4 + warp;
        // while: megakernel_croqtile.co:154.3
        while ((it < items)) {
          int64_t tkn = (it / out_dim);
          int64_t row = (it % out_dim);
          int64_t w_row = (w_off + row_bytes * row);
          int64_t x_off = (in_dim * tkn + x_base);
          int64_t xs_off = (units32 * tkn + xs_base);
          float partial = 0.000000f;
          // if-else: megakernel_croqtile.co:161.5
          if ((type == 0)) {
            int k = lane;
            // while: megakernel_croqtile.co:163.1
            while ((k < in_dim)) {
              partial = partial + *((float*)wf + (w_row / static_cast<int64_t>(4) + k)) * *((float*)act + (k + x_off));
              k = k + static_cast<int64_t>(32);
            } // end while: megakernel_croqtile.co:163.1
          } // end if-else: megakernel_croqtile.co:161.5
          // if-else: megakernel_croqtile.co:168.5
          if ((type == 1)) {
            int u = lane;
            // while: megakernel_croqtile.co:170.1
            while ((u < units32)) {
              int64_t boff = w_row + u * static_cast<int64_t>(18);
              float d = choreo::f16_to_f32(*((f16*)wh + boff / static_cast<int64_t>(2)));
              float xscale = *((float*)act + (u + xs_off));
              int isum = 0;
              // with-in: megakernel_croqtile.co:175.3
              {
                [[maybe_unused]] int __iv_i = 0;
                // foreach: megakernel_croqtile.co:175.3
                for (int __iv_i = 0; __iv_i < 16; ++__iv_i) {
                  int byte = static_cast<int>(*((unsigned char*)wb + (boff + static_cast<int64_t>(2) + __iv_i)));
                  int lo = ((byte & 15) - 8);
                  int hi = ((byte >> 4) - 8);
                  isum = isum + lo * static_cast<int>(*((signed char*)q8 + (x_off + u * static_cast<int64_t>(32) + __iv_i))) + hi * static_cast<int>(*((signed char*)q8 + (x_off + u * static_cast<int64_t>(32) + static_cast<int64_t>(16) + __iv_i)));
                } // __iv_i
              }
              partial = partial + d * xscale * static_cast<float>(isum);
              u = u + static_cast<int64_t>(32);
            } // end while: megakernel_croqtile.co:170.1
          } // end if-else: megakernel_croqtile.co:168.5
          // if-else: megakernel_croqtile.co:185.5
          if ((type == 2)) {
            int u = lane;
            // while: megakernel_croqtile.co:187.1
            while ((u < units32)) {
              int64_t boff = w_row + u * static_cast<int64_t>(20);
              float d = choreo::f16_to_f32(*((f16*)wh + boff / static_cast<int64_t>(2)));
              float m = choreo::f16_to_f32(*((f16*)wh + (boff / static_cast<int64_t>(2) + static_cast<int64_t>(1))));
              float xscale = *((float*)act + (u + xs_off));
              int isum = 0;
              int asum = 0;
              // with-in: megakernel_croqtile.co:194.3
              {
                [[maybe_unused]] int __iv_i = 0;
                // foreach: megakernel_croqtile.co:194.3
                for (int __iv_i = 0; __iv_i < 16; ++__iv_i) {
                  int byte = static_cast<int>(*((unsigned char*)wb + (boff + static_cast<int64_t>(4) + __iv_i)));
                  int lo = (byte & 15);
                  int hi = (byte >> 4);
                  int alo = static_cast<int>(*((signed char*)q8 + (x_off + u * static_cast<int64_t>(32) + __iv_i)));
                  int ahi = static_cast<int>(*((signed char*)q8 + (x_off + u * static_cast<int64_t>(32) + static_cast<int64_t>(16) + __iv_i)));
                  isum = (ahi * hi + (isum + alo * lo));
                  asum = (asum + ahi + alo);
                } // __iv_i
              }
              partial = partial + xscale * (d * static_cast<float>(isum) + m * static_cast<float>(asum));
              u = u + static_cast<int64_t>(32);
            } // end while: megakernel_croqtile.co:187.1
          } // end if-else: megakernel_croqtile.co:185.5
          // if-else: megakernel_croqtile.co:207.5
          if ((type == 3)) {
            int64_t G = static_cast<int64_t>(0);
            // while: megakernel_croqtile.co:209.1
            while ((G < units32)) {
              int64_t sb_i = G / static_cast<int64_t>(8);
              int64_t g = G - sb_i * static_cast<int64_t>(8);
              int64_t sbase = w_row + sb_i * static_cast<int64_t>(176);
              float d = choreo::f16_to_f32(*((f16*)wh + sbase / static_cast<int64_t>(2)));
              float dmin = choreo::f16_to_f32(*((f16*)wh + (sbase / static_cast<int64_t>(2) + static_cast<int64_t>(1))));
              int sc = 0;
              int mn = 0;
              // if-else: megakernel_croqtile.co:217.3
              if ((g < 4)) {
                sc = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(4) + g))) & 63;
                mn = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(8) + g))) & 63;
              } else {
                int64_t i = g - static_cast<int64_t>(4);
                int lo_s = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(4) + i)));
                int hi_s = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(8) + i)));
                int top = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(12) + i)));
                sc = (top & 15 | lo_s / 64 * 16);
                mn = (top / 16 | hi_s / 64 * 16);
              } // end if-else: megakernel_croqtile.co:217.3
              int64_t g_half = g / static_cast<int64_t>(2);
              int ql_b = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(48) + g_half * static_cast<int64_t>(32) + lane)));
              int low = g - g_half * static_cast<int64_t>(2) == 1 ? (ql_b / 16) : (ql_b - ql_b / 16 * 16);
              int qh_b = static_cast<int>(*((unsigned char*)wb + (sbase + static_cast<int64_t>(16) + lane)));
              int64_t k = static_cast<int64_t>(0);
              int pw = 1;
              // while: megakernel_croqtile.co:234.3
              while ((k < g)) {
                pw = (pw * 2);
                k = k + static_cast<int64_t>(1);
              } // end while: megakernel_croqtile.co:234.3
              int hb = (qh_b / pw);
              int high = (hb - hb / 2 * 2);
              int q = (high * 16 + low);
              float wv = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
              float xscale = *((float*)act + (G + xs_off));
              int qa = static_cast<int>(*((signed char*)q8 + (x_off + G * static_cast<int64_t>(32) + lane)));
              partial = partial + wv * (xscale * static_cast<float>(qa));
              G = G + static_cast<int64_t>(1);
            } // end while: megakernel_croqtile.co:209.1
          } // end if-else: megakernel_croqtile.co:207.5
          // if-else: megakernel_croqtile.co:248.5
          if ((type == 4)) {
            int64_t sbi = static_cast<int64_t>(0);
            int64_t n_sb = in_dim / static_cast<int64_t>(256);
            // while: megakernel_croqtile.co:251.1
            while ((sbi < n_sb)) {
              int64_t blk = w_row + sbi * static_cast<int64_t>(210);
              float d = choreo::f16_to_f32(*((f16*)wh + (blk / static_cast<int64_t>(2) + static_cast<int64_t>(104))));
              int64_t g = static_cast<int64_t>(0);
              // while: megakernel_croqtile.co:255.3
              while ((g < 8)) {
                int64_t chunk = g / static_cast<int64_t>(4);
                int64_t rem = g - chunk * static_cast<int64_t>(4);
                int64_t rem_hi = rem / static_cast<int64_t>(2);
                int64_t p2 = rem - rem_hi * static_cast<int64_t>(2);
                int lb = static_cast<int>(*((unsigned char*)wb + (blk + chunk * static_cast<int64_t>(64) + p2 * static_cast<int64_t>(32) + lane)));
                int nib = (rem_hi == 1 ? lb / 16 : lb - lb / 16 * 16);
                int qh_b = static_cast<int>(*((unsigned char*)wb + (blk + static_cast<int64_t>(128) + chunk * static_cast<int64_t>(32) + lane)));
                int64_t k = static_cast<int64_t>(0);
                int pw = 1;
                // while: megakernel_croqtile.co:265.5
                while ((k < rem)) {
                  pw = (pw * 4);
                  k = k + static_cast<int64_t>(1);
                } // end while: megakernel_croqtile.co:265.5
                int hb = (qh_b / pw);
                int qh_bits = (hb - hb / 4 * 4);
                int q = (nib + qh_bits * 16 - 32);
                int sraw = static_cast<int>(*((unsigned char*)wb + (blk + static_cast<int64_t>(192) + g * static_cast<int64_t>(2) + lane / static_cast<int64_t>(16))));
                int sc = (sraw >= 128 ? sraw - 256 : sraw);
                float wv = d * static_cast<float>(sc) * static_cast<float>(q);
                partial = partial + wv * *((float*)act + (x_off + sbi * static_cast<int64_t>(256) + g * static_cast<int64_t>(32) + lane));
                g = g + static_cast<int64_t>(1);
              } // end while: megakernel_croqtile.co:255.3
              sbi = sbi + static_cast<int64_t>(1);
            } // end while: megakernel_croqtile.co:251.1
          } // end if-else: megakernel_croqtile.co:248.5
          *((float*)red + __choreo_vtid_x) = partial;
          __syncwarp();
          // if-else: megakernel_croqtile.co:283.5
          if ((lane < 16)) {
            *((float*)red + __choreo_vtid_x) = *((float*)red + __choreo_vtid_x) + *((float*)red + (__choreo_vtid_x + 16));
          } // end if-else: megakernel_croqtile.co:283.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:285.5
          if ((lane < 8)) {
            *((float*)red + __choreo_vtid_x) = *((float*)red + __choreo_vtid_x) + *((float*)red + (__choreo_vtid_x + 8));
          } // end if-else: megakernel_croqtile.co:285.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:287.5
          if ((lane < 4)) {
            *((float*)red + __choreo_vtid_x) = *((float*)red + __choreo_vtid_x) + *((float*)red + (__choreo_vtid_x + 4));
          } // end if-else: megakernel_croqtile.co:287.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:289.5
          if ((lane < 2)) {
            *((float*)red + __choreo_vtid_x) = *((float*)red + __choreo_vtid_x) + *((float*)red + (__choreo_vtid_x + 2));
          } // end if-else: megakernel_croqtile.co:289.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:291.5
          if ((lane < 1)) {
            *((float*)red + __choreo_vtid_x) = *((float*)red + __choreo_vtid_x) + *((float*)red + (__choreo_vtid_x + 1));
          } // end if-else: megakernel_croqtile.co:291.5
          __syncwarp();
          // if-else: megakernel_croqtile.co:293.5
          if ((lane == 0)) {
            float v = *((float*)red + warp * static_cast<int64_t>(32));
            int64_t index = (row + out_dim * tkn);
            // if-else: megakernel_croqtile.co:296.7
            if ((epi == 1)) {
              v = v + *((float*)act + (epi_off + index));
            } // end if-else: megakernel_croqtile.co:296.7
            // if-else: megakernel_croqtile.co:297.7
            if ((epi == 2)) {
              float g = *((float*)act + (epi_off + index));
              v = v * (g / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * g)));
            } // end if-else: megakernel_croqtile.co:297.7
            // if-else: megakernel_croqtile.co:301.7
            if ((epi == 3)) {
              v = 1.000000f / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * v));
            } // end if-else: megakernel_croqtile.co:301.7
            // if-else: megakernel_croqtile.co:302.7
            if ((epi == 4)) {
              float z = v + *((float*)wf + (bias_off / static_cast<int64_t>(4) + row));
              float sp = z;
              // if-else: megakernel_croqtile.co:305.9
              if (z <= 20.000000f) {
                sp = choreo::nv_cute::numerics::log(1.000000f + choreo::nv_cute::numerics::exp(z));
              } // end if-else: megakernel_croqtile.co:305.9
              v = sp * *((float*)wf + (scale_off / static_cast<int64_t>(4) + row));
            } // end if-else: megakernel_croqtile.co:302.7
            *((float*)act + (out_off + index)) = v;
          } // end if-else: megakernel_croqtile.co:293.5
          __syncwarp();
          it = it + static_cast<int64_t>(1824);
        } // end while: megakernel_croqtile.co:154.3
      } // end if-else: megakernel_croqtile.co:130.1
      // if-else: megakernel_croqtile.co:314.1
      if ((op == 4)) {
        int64_t conv_x = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t conv_w = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t conv_out = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t conv_row0 = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t conv_batch = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t conv_ch = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t conv_taps = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t conv_total = (conv_batch * conv_ch);
        int64_t conv_it = static_cast<int64_t>((blockIdx.x * 128 + __choreo_vtid_x));
        // while: megakernel_croqtile.co:324.3
        while ((conv_it < conv_total)) {
          int64_t conv_r = (conv_it / conv_ch);
          int64_t conv_c = (conv_it % conv_ch);
          int64_t conv_win = *((int64_t*)seqs + (conv_row0 + conv_r)*8 + 2);
          int64_t conv_past = *((int64_t*)seqs + (conv_row0 + conv_r)*8 + 4);
          float conv_xv = *((float*)act + (conv_x + conv_c + conv_ch * conv_r));
          float conv_acc = 0.000000f;
          int64_t conv_j = static_cast<int64_t>(0);
          // while: megakernel_croqtile.co:332.5
          while ((conv_j < conv_taps)) {
            int64_t conv_slot = (conv_past + static_cast<int64_t>(1) + conv_j) % conv_taps;
            float conv_v = conv_j == conv_taps - static_cast<int64_t>(1) ? conv_xv : *((float*)st + (conv_c + (conv_win + conv_ch * conv_slot)));
            conv_acc = conv_acc + *((float*)wf + (conv_w / static_cast<int64_t>(4) + (conv_taps * conv_c) + conv_j)) * conv_v;
            conv_j = conv_j + static_cast<int64_t>(1);
          } // end while: megakernel_croqtile.co:332.5
          float conv_sig = conv_acc / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * conv_acc));
          *((float*)act + (conv_out + conv_c + conv_ch * conv_r)) = conv_sig;
          *((float*)st + (conv_c + (conv_ch * (conv_past % conv_taps) + conv_win))) = conv_xv;
          conv_it = conv_it + static_cast<int64_t>(58368);
        } // end while: megakernel_croqtile.co:324.3
      } // end if-else: megakernel_croqtile.co:314.1
      // if-else: megakernel_croqtile.co:344.1
      if ((op == 5)) {
        int64_t qkv_off = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t alpha_off = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t beta_off = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t out_off = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t seq_row0 = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t batch = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t heads = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t key_heads = *((int64_t*)prog + (__iv_pc * 32) + 8);
        int64_t key_dim = *((int64_t*)prog + (__iv_pc * 32) + 9);
        int64_t value_dim = *((int64_t*)prog + (__iv_pc * 32) + 10);
        int64_t gdn_qdim = (key_dim * key_heads);
        int64_t gdn_channels = static_cast<int64_t>(static_cast<int64_t>(2) * gdn_qdim + (heads * value_dim));
        float gdn_scale = 1.000000f / choreo::nv_cute::numerics::sqrt(static_cast<float>(key_dim));
        float* gdn_q = (float*)(anon_23 + 512);
        float* gdn_k = (float*)(anon_23 + 0);
        int gdn_task = blockIdx.x;
        // while: megakernel_croqtile.co:361.3
        while ((gdn_task < batch * heads)) {
          int64_t gdn_row = (gdn_task / heads);
          int64_t gdn_head = (gdn_task % heads);
          int64_t gdn_kh = (gdn_head % key_heads);
          int64_t gdn_base = (qkv_off + gdn_channels * gdn_row);
          int64_t gdn_rec = *((int64_t*)seqs + (seq_row0 + gdn_row)*8 + 3);
          int gdn_kk = __choreo_vtid_x;
          // while: megakernel_croqtile.co:368.5
          while ((gdn_kk < key_dim)) {
            *((float*)gdn_q + gdn_kk) = *((float*)act + (gdn_base + key_dim * gdn_kh + gdn_kk));
            *((float*)gdn_k + gdn_kk) = *((float*)act + (gdn_qdim + gdn_base + key_dim * gdn_kh + gdn_kk));
            gdn_kk = gdn_kk + static_cast<int64_t>(128);
          } // end while: megakernel_croqtile.co:368.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:374.5
          if ((__choreo_vtid_x < value_dim)) {
            float gdn_decay = choreo::nv_cute::numerics::exp(*((float*)act + (alpha_off + gdn_head + heads * gdn_row)));
            float gdn_beta = *((float*)act + (beta_off + gdn_head + heads * gdn_row));
            float gdn_v = *((float*)act + (gdn_base + static_cast<int64_t>(2) * gdn_qdim + (value_dim * gdn_head) + __choreo_vtid_x));
            float gdn_ks = 0.000000f;
            int64_t gdn_i = static_cast<int64_t>(0);
            // while: megakernel_croqtile.co:380.7
            while ((gdn_i < key_dim)) {
              gdn_ks = gdn_ks + *((float*)st + ((value_dim * (gdn_i + key_dim * gdn_head) + gdn_rec) + __choreo_vtid_x)) * *((float*)gdn_k + gdn_i);
              gdn_i = gdn_i + static_cast<int64_t>(1);
            } // end while: megakernel_croqtile.co:380.7
            float gdn_delta = (gdn_v - gdn_decay * gdn_ks) * gdn_beta;
            float gdn_value = 0.000000f;
            int64_t gdn_j = static_cast<int64_t>(0);
            // while: megakernel_croqtile.co:387.7
            while ((gdn_j < key_dim)) {
              int64_t gdn_idx = (value_dim * (gdn_j + key_dim * gdn_head) + gdn_rec) + __choreo_vtid_x;
              float gdn_cell = *((float*)st + gdn_idx) * gdn_decay + *((float*)gdn_k + gdn_j) * gdn_delta;
              *((float*)st + gdn_idx) = gdn_cell;
              gdn_value = gdn_value + gdn_cell * *((float*)gdn_q + gdn_j);
              gdn_j = gdn_j + static_cast<int64_t>(1);
            } // end while: megakernel_croqtile.co:387.7
            *((float*)act + ((out_off + value_dim * (gdn_head + heads * gdn_row)) + __choreo_vtid_x)) = gdn_value * gdn_scale;
          } // end if-else: megakernel_croqtile.co:374.5
          __syncthreads();
          gdn_task = gdn_task + static_cast<int64_t>(456);
        } // end while: megakernel_croqtile.co:361.3
      } // end if-else: megakernel_croqtile.co:344.1
      // if-else: megakernel_croqtile.co:400.1
      if ((op == 6)) {
        int64_t rope_x = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t rope_cos = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t rope_sin = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t rope_row0 = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t rope_batch = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t rope_heads = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t rope_width = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t rope_rot = *((int64_t*)prog + (__iv_pc * 32) + 8);
        int64_t rope_half = rope_rot / static_cast<int64_t>(2);
        int64_t rope_pairs = (rope_half * rope_heads);
        int64_t rope_total = (rope_batch * rope_pairs);
        int64_t rope_it = static_cast<int64_t>((blockIdx.x * 128 + __choreo_vtid_x));
        // while: megakernel_croqtile.co:413.3
        while ((rope_it < rope_total)) {
          int64_t rope_r = (rope_it / rope_pairs);
          int64_t rope_rem = (rope_it % rope_pairs);
          int64_t rope_h = (rope_rem / rope_half);
          int64_t rope_i = (rope_rem % rope_half);
          int64_t rope_past = *((int64_t*)seqs + (rope_row0 + rope_r)*8 + 4);
          int64_t rope_tab = (rope_i + rope_half * rope_past);
          float rope_cv = *((float*)wf + (rope_cos / static_cast<int64_t>(4) + rope_tab));
          float rope_sv = *((float*)wf + (rope_sin / static_cast<int64_t>(4) + rope_tab));
          int64_t rope_base = (rope_x + rope_width * (rope_h + rope_heads * rope_r));
          float rope_lo = *((float*)act + (rope_base + rope_i));
          float rope_hi = *((float*)act + (rope_half + (rope_base + rope_i)));
          *((float*)act + (rope_base + rope_i)) = rope_lo * rope_cv - rope_hi * rope_sv;
          *((float*)act + (rope_half + (rope_base + rope_i))) = rope_lo * rope_sv + rope_hi * rope_cv;
          rope_it = rope_it + static_cast<int64_t>(58368);
        } // end while: megakernel_croqtile.co:413.3
      } // end if-else: megakernel_croqtile.co:400.1
      // if-else: megakernel_croqtile.co:430.1
      if ((op == 7)) {
        int64_t cache_k = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t cache_v = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t cache_row0 = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t cache_batch = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t cache_width = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t cache_total = (cache_batch * cache_width);
        int64_t cache_it = static_cast<int64_t>((blockIdx.x * 128 + __choreo_vtid_x));
        // while: megakernel_croqtile.co:438.3
        while ((cache_it < cache_total)) {
          int64_t cache_r = (cache_it / cache_width);
          int64_t cache_c = (cache_it % cache_width);
          int64_t cache_past = *((int64_t*)seqs + (cache_row0 + cache_r)*8 + 4);
          int64_t cache_kd = *((int64_t*)seqs + (cache_row0 + cache_r)*8) + (cache_width * cache_past) + cache_c;
          int64_t cache_vd = *((int64_t*)seqs + (cache_row0 + cache_r)*8 + 1) + (cache_width * cache_past) + cache_c;
          *((float*)st + cache_kd) = *((float*)act + (cache_k + cache_c + cache_width * cache_r));
          *((float*)st + cache_vd) = *((float*)act + (cache_v + cache_c + cache_width * cache_r));
          cache_it = cache_it + static_cast<int64_t>(58368);
        } // end while: megakernel_croqtile.co:438.3
      } // end if-else: megakernel_croqtile.co:430.1
      // if-else: megakernel_croqtile.co:449.1
      if ((op == 8)) {
        int64_t at_q_off = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t at_qg_off = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t at_out_off = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t at_seq0 = *((int64_t*)prog + (__iv_pc * 32) + 4);
        int64_t at_batch = *((int64_t*)prog + (__iv_pc * 32) + 5);
        int64_t at_heads = *((int64_t*)prog + (__iv_pc * 32) + 6);
        int64_t at_kv_heads = *((int64_t*)prog + (__iv_pc * 32) + 7);
        int64_t at_width = *((int64_t*)prog + (__iv_pc * 32) + 8);
        int64_t at_group = (at_heads / at_kv_heads);
        int64_t at_total = (at_batch * at_heads);
        float at_norm = choreo::nv_cute::numerics::sqrt(static_cast<float>(at_width));
        float* at_sc = (float*)(anon_23 + 1536);
        float* at_ms = (float*)(anon_23 + 1664);
        float* at_red = (float*)(anon_23 + 1024);
        float* at_acc = (float*)(anon_23 + 0);
        int at_task = blockIdx.x;
        // while: megakernel_croqtile.co:466.3
        while ((at_task < at_total)) {
          int64_t at_row = (at_task / at_heads);
          int64_t at_head = (at_task % at_heads);
          int64_t at_kvh = (at_head / at_group);
          int64_t at_srow = (at_seq0 + at_row);
          int64_t at_k_off = *((int64_t*)seqs + (at_srow * 8));
          int64_t at_v_off = *((int64_t*)seqs + (at_srow * 8) + 1);
          int64_t at_past = *((int64_t*)seqs + (at_srow * 8) + 4);
          int64_t at_head_off = (at_width * (at_head + at_heads * at_row));
          int64_t at_q_base = (at_q_off + at_head_off);
          int at_warp = __choreo_vtid_x / 32;
          int at_lane = __choreo_vtid_x % 32;
          // if-else: megakernel_croqtile.co:478.5
          if ((__choreo_vtid_x == 0)) {
            *((float*)at_ms) = -300000000549775575777803994281145270272.000000f;
            *((float*)at_ms + 1) = 0.000000f;
          } // end if-else: megakernel_croqtile.co:478.5
          *((float*)at_acc + __choreo_vtid_x) = 0.000000f;
          *((float*)at_acc + (__choreo_vtid_x + 128)) = 0.000000f;
          __syncthreads();
          int64_t at_first = static_cast<int64_t>(0);
          // while: megakernel_croqtile.co:486.5
          while ((at_first <= at_past)) {
            int64_t at_rem = at_past + static_cast<int64_t>(1) - at_first;
            int64_t at_count = (at_rem < 16) ? at_rem : static_cast<int64_t>(16);
            int at_j = at_warp;
            // while: megakernel_croqtile.co:490.7
            while ((at_j < at_count)) {
              int64_t at_key = (at_first + at_j);
              int64_t at_kbase = (at_k_off + at_width * (at_kvh + at_kv_heads * at_key));
              float at_part = 0.000000f;
              int at_d = at_lane;
              // while: megakernel_croqtile.co:495.9
              while ((at_d < at_width)) {
                at_part = at_part + *((float*)act + (at_q_base + at_d)) * *((float*)st + (at_d + at_kbase));
                at_d = at_d + static_cast<int64_t>(32);
              } // end while: megakernel_croqtile.co:495.9
              *((float*)at_red + __choreo_vtid_x) = at_part;
              __syncwarp();
              // if-else: megakernel_croqtile.co:501.9
              if ((at_lane == 0)) {
                float at_dot = 0.000000f;
                int64_t at_l = static_cast<int64_t>(0);
                // while: megakernel_croqtile.co:504.11
                while ((at_l < 32)) {
                  at_dot = at_dot + *((float*)at_red + (at_warp * static_cast<int64_t>(32) + at_l));
                  at_l = at_l + static_cast<int64_t>(1);
                } // end while: megakernel_croqtile.co:504.11
                *((float*)at_sc + at_j) = at_dot / at_norm;
              } // end if-else: megakernel_croqtile.co:501.9
              __syncwarp();
              at_j = at_j + static_cast<int64_t>(4);
            } // end while: megakernel_croqtile.co:490.7
            __syncthreads();
            // if-else: megakernel_croqtile.co:514.7
            if ((__choreo_vtid_x == 0)) {
              float at_old_m = *((float*)at_ms);
              float at_tmax = at_old_m;
              int64_t at_c = static_cast<int64_t>(0);
              // while: megakernel_croqtile.co:518.9
              while ((at_c < at_count)) {
                at_tmax = (choreo::nv_cute::numerics::max)(at_tmax, *((float*)at_sc + at_c));
                at_c = at_c + static_cast<int64_t>(1);
              } // end while: megakernel_croqtile.co:518.9
              float at_r = choreo::nv_cute::numerics::exp(at_old_m - at_tmax);
              float at_sum = 0.000000f;
              at_c = static_cast<int64_t>(0);
              // while: megakernel_croqtile.co:525.9
              while ((at_c < at_count)) {
                float at_p = choreo::nv_cute::numerics::exp(*((float*)at_sc + at_c) - at_tmax);
                *((float*)at_sc + at_c) = at_p;
                at_sum = at_sum + at_p;
                at_c = at_c + static_cast<int64_t>(1);
              } // end while: megakernel_croqtile.co:525.9
              *((float*)at_ms) = at_tmax;
              *((float*)at_ms + 1) = *((float*)at_ms + 1) * at_r + at_sum;
              *((float*)at_ms + 2) = at_r;
            } // end if-else: megakernel_croqtile.co:514.7
            __syncthreads();
            float at_r2 = *((float*)at_ms + 2);
            float at_v0 = 0.000000f;
            float at_v1 = 0.000000f;
            int64_t at_c2 = static_cast<int64_t>(0);
            // while: megakernel_croqtile.co:540.7
            while ((at_c2 < at_count)) {
              int64_t at_vkey = (at_first + at_c2);
              float at_pw = *((float*)at_sc + at_c2);
              int64_t at_vb = (at_v_off + at_width * (at_kvh + at_kv_heads * at_vkey));
              // if-else: megakernel_croqtile.co:544.9
              if ((__choreo_vtid_x < at_width)) {
                at_v0 = at_v0 + at_pw * *((float*)st + (at_vb + __choreo_vtid_x));
              } // end if-else: megakernel_croqtile.co:544.9
              // if-else: megakernel_croqtile.co:545.9
              if ((__choreo_vtid_x + 128 < at_width)) {
                at_v1 = at_v1 + at_pw * *((float*)st + (at_vb + __choreo_vtid_x + static_cast<int64_t>(128)));
              } // end if-else: megakernel_croqtile.co:545.9
              at_c2 = at_c2 + static_cast<int64_t>(1);
            } // end while: megakernel_croqtile.co:540.7
            // if-else: megakernel_croqtile.co:548.7
            if ((__choreo_vtid_x < at_width)) {
              *((float*)at_acc + __choreo_vtid_x) = *((float*)at_acc + __choreo_vtid_x) * at_r2 + at_v0;
            } // end if-else: megakernel_croqtile.co:548.7
            // if-else: megakernel_croqtile.co:549.7
            if ((__choreo_vtid_x + 128 < at_width)) {
              *((float*)at_acc + (__choreo_vtid_x + 128)) = *((float*)at_acc + (__choreo_vtid_x + 128)) * at_r2 + at_v1;
            } // end if-else: megakernel_croqtile.co:549.7
            __syncthreads();
            at_first = at_first + static_cast<int64_t>(16);
          } // end while: megakernel_croqtile.co:486.5
          float at_den = *((float*)at_ms + 1);
          // if-else: megakernel_croqtile.co:554.5
          if ((__choreo_vtid_x < at_width)) {
            float at_g = *((float*)act + (at_qg_off + static_cast<int64_t>(2) * at_head_off + at_width + __choreo_vtid_x));
            *((float*)act + ((at_out_off + at_head_off) + __choreo_vtid_x)) = *((float*)at_acc + __choreo_vtid_x) / at_den * (1.000000f / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * at_g)));
          } // end if-else: megakernel_croqtile.co:554.5
          // if-else: megakernel_croqtile.co:558.5
          if ((__choreo_vtid_x + 128 < at_width)) {
            float at_g1 = *((float*)act + (at_qg_off + static_cast<int64_t>(2) * at_head_off + at_width + __choreo_vtid_x + static_cast<int64_t>(128)));
            *((float*)act + ((at_out_off + at_head_off) + __choreo_vtid_x + static_cast<int64_t>(128))) = *((float*)at_acc + (__choreo_vtid_x + 128)) / at_den * (1.000000f / (1.000000f + choreo::nv_cute::numerics::exp(-1.000000f * at_g1)));
          } // end if-else: megakernel_croqtile.co:558.5
          __syncthreads();
          at_task = at_task + static_cast<int64_t>(456);
        } // end while: megakernel_croqtile.co:466.3
      } // end if-else: megakernel_croqtile.co:449.1
      // if-else: megakernel_croqtile.co:566.1
      if ((op == 9)) {
        int64_t a_x = *((int64_t*)prog + (__iv_pc * 32) + 1);
        int64_t a_ids = *((int64_t*)prog + (__iv_pc * 32) + 2);
        int64_t a_batch = *((int64_t*)prog + (__iv_pc * 32) + 3);
        int64_t a_width = *((int64_t*)prog + (__iv_pc * 32) + 4);
        float* a_val = (float*)(anon_23 + 1024);
        int* a_idx = (int*)(anon_23 + 512);
        int* a_bad = (int*)(anon_23 + 0);
        int a_row = blockIdx.x;
        // while: megakernel_croqtile.co:575.3
        while ((a_row < a_batch)) {
          float a_best = -340282346638528859811704183484516925440.000000f;
          int a_bi = 2147483647LL;
          int a_nb = 0;
          int a_i = __choreo_vtid_x;
          // while: megakernel_croqtile.co:580.5
          while ((a_i < a_width)) {
            float a_v = *((float*)act + (a_row * a_width + a_x + a_i));
            // if-else: megakernel_croqtile.co:582.7
            if (!(choreo::nv_cute::numerics::fabs(a_v) <= 340282346638528859811704183484516925440.000000f)) {
              a_nb = 1;
            } // end if-else: megakernel_croqtile.co:582.7
            // if-else: megakernel_croqtile.co:583.7
            if ((a_v > a_best) || (a_v == a_best) && static_cast<int>(a_i) < a_bi) {
              a_best = a_v;
              a_bi = static_cast<int>(a_i);
            } // end if-else: megakernel_croqtile.co:583.7
            a_i = a_i + static_cast<int64_t>(128);
          } // end while: megakernel_croqtile.co:580.5
          *((float*)a_val + __choreo_vtid_x) = a_best;
          *((int*)a_idx + __choreo_vtid_x) = a_bi;
          *((int*)a_bad + __choreo_vtid_x) = a_nb;
          __syncthreads();
          // if-else: megakernel_croqtile.co:593.5
          if ((__choreo_vtid_x < 64)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 64));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 64));
            [[maybe_unused]] auto anon_2 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_1 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_0 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:596.7
            if ((a_ov > anon_0 || a_ov == anon_1 && a_oi < anon_2)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:596.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 64));
          } // end if-else: megakernel_croqtile.co:593.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:603.5
          if ((__choreo_vtid_x < 32)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 32));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 32));
            [[maybe_unused]] auto anon_5 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_4 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_3 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:606.7
            if ((a_ov > anon_3 || a_ov == anon_4 && a_oi < anon_5)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:606.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 32));
          } // end if-else: megakernel_croqtile.co:603.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:613.5
          if ((__choreo_vtid_x < 16)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 16));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 16));
            [[maybe_unused]] auto anon_8 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_7 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_6 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:616.7
            if ((a_ov > anon_6 || a_ov == anon_7 && a_oi < anon_8)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:616.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 16));
          } // end if-else: megakernel_croqtile.co:613.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:623.5
          if ((__choreo_vtid_x < 8)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 8));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 8));
            [[maybe_unused]] auto anon_11 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_10 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_9 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:626.7
            if ((a_ov > anon_9 || a_ov == anon_10 && a_oi < anon_11)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:626.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 8));
          } // end if-else: megakernel_croqtile.co:623.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:633.5
          if ((__choreo_vtid_x < 4)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 4));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 4));
            [[maybe_unused]] auto anon_14 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_13 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_12 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:636.7
            if ((a_ov > anon_12 || a_ov == anon_13 && a_oi < anon_14)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:636.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 4));
          } // end if-else: megakernel_croqtile.co:633.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:643.5
          if ((__choreo_vtid_x < 2)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 2));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 2));
            [[maybe_unused]] auto anon_17 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_16 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_15 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:646.7
            if ((a_ov > anon_15 || a_ov == anon_16 && a_oi < anon_17)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:646.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 2));
          } // end if-else: megakernel_croqtile.co:643.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:653.5
          if ((__choreo_vtid_x < 1)) {
            float a_ov = *((float*)a_val + (__choreo_vtid_x + 1));
            int a_oi = *((int*)a_idx + (__choreo_vtid_x + 1));
            [[maybe_unused]] auto anon_20 = *((int*)a_idx + __choreo_vtid_x);
            [[maybe_unused]] auto anon_19 = *((float*)a_val + __choreo_vtid_x);
            [[maybe_unused]] auto anon_18 = *((float*)a_val + __choreo_vtid_x);
            // if-else: megakernel_croqtile.co:656.7
            if ((a_ov > anon_18 || a_ov == anon_19 && a_oi < anon_20)) {
              *((float*)a_val + __choreo_vtid_x) = a_ov;
              *((int*)a_idx + __choreo_vtid_x) = a_oi;
            } // end if-else: megakernel_croqtile.co:656.7
            *((int*)a_bad + __choreo_vtid_x) = *((int*)a_bad + __choreo_vtid_x) | *((int*)a_bad + (__choreo_vtid_x + 1));
          } // end if-else: megakernel_croqtile.co:653.5
          __syncthreads();
          // if-else: megakernel_croqtile.co:663.5
          if ((__choreo_vtid_x == 0)) {
            [[maybe_unused]] auto anon_21 = *((int*)a_bad);
            // if-else: megakernel_croqtile.co:664.7
            if ((anon_21 != 0)) {
              *((int*)tok + (a_ids + a_row)) = -1;
            } // end if-else: megakernel_croqtile.co:664.7
            [[maybe_unused]] auto anon_22 = *((int*)a_bad);
            // if-else: megakernel_croqtile.co:665.7
            if ((anon_22 == 0)) {
              *((int*)tok + (a_ids + a_row)) = *((int*)a_idx);
            } // end if-else: megakernel_croqtile.co:665.7
          } // end if-else: megakernel_croqtile.co:663.5
          __syncthreads();
          a_row = a_row + static_cast<int64_t>(456);
        } // end while: megakernel_croqtile.co:575.3
      } // end if-else: megakernel_croqtile.co:566.1
      cooperative_groups::this_grid().sync();
    } // __iv_pc
  }
  } // end parallel-by
}

// ---- appended by build_co.sh: cooperative launcher (do not edit) ----
struct MkArgs {
    int64_t * prog;
    int64_t * seqs;
    unsigned char * wb;
    f16 * wh;
    float * wf;
    float * act;
    signed char * q8;
    float * st;
    int * tok;
    unsigned AN;
    unsigned NI;
    unsigned NS;
    unsigned QN;
    unsigned SN;
    unsigned TN;
    unsigned WB;
    unsigned WF;
    unsigned WH;
};
inline cudaError_t megakernel_launch(const MkArgs& a, cudaStream_t stream = 0) {
    void* args[] = {(void*)&a.prog, (void*)&a.seqs, (void*)&a.wb, (void*)&a.wh, (void*)&a.wf, (void*)&a.act, (void*)&a.q8, (void*)&a.st, (void*)&a.tok, (void*)&a.AN, (void*)&a.NI, (void*)&a.NS, (void*)&a.QN, (void*)&a.SN, (void*)&a.TN, (void*)&a.WB, (void*)&a.WF, (void*)&a.WH};
    return cudaLaunchCooperativeKernel((const void*)__choreo_device_megakernel, dim3(456), dim3(128), args, 0, stream);
}
constexpr int kMkBlocks = 456;
// Resident capacity of the cooperative grid: kMkBlocks must not exceed it.
inline int megakernel_resident_blocks() {
    int device = 0, sms = 0, per_sm = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, (const void*)__choreo_device_megakernel, 128, 0) != cudaSuccess) return 0;
    return sms * per_sm;
}
