# FlashAttention-3 (forward, Hopper)

Source: https://github.com/sgl-project/sgl-flash-attn, branch `sgl-kernel`,
commit 3763ec0236950c0f419f5f342d3b18eaeb0e19cc — the FA3 that SGLang serves with.
License: BSD-3-Clause (`LICENSE`).

Vendored unmodified from `hopper/`: the forward headers, the split-KV combine,
the varlen scheduler preparation and the fp16 head-dim-256 instantiations.
Backward, softcap, bf16/fp8 and other head dims are not vendored.

Glue (not from upstream): `inference/src/kernel/cuda/fa3_attention.cu` fills
`Flash_fwd_params` without torch, following `mha_fwd` in `hopper/flash_api.cpp`.
CUTLASS is the one the CroqTile build already uses (`CUTLASS_ROOT`, 4.2.x).

Build configuration (`inference/CMakeLists.txt`, `INSTINCT_WITH_FA3`): SM90a
with SGLang's `sgl_fa3` flags, plus `FLASHATTENTION_DISABLE_{BACKWARD,DROPOUT,
UNEVEN_K,APPENDKV,SPARSE_MASK,SOFTCAP,LOCAL,HDIMDIFF64_256}` and
`FLASHATTENTION_VARLEN_ONLY_SPLIT_PAGED_SOFTCAP`.
