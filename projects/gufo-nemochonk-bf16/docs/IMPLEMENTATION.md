# Implementation history

Upstream base: `1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9` (Gufo 0.45.0 development). The source diff contains 23 files, 2,656 insertions and 207 deletions. The implementation was developed in three commits; only their actual source delta is distributed here.

## 1. Native BF16 inference and MTP

Original change: `57982b1f7839e62036094b59ff22ec63b9d9ed0a`.

Problem: the original Gufo provider accepted the Q4-layout variant but rejected the tested UD-Q8_K_XL GGUF with “No text provider found for model architecture”. The tested alternate GGUF had the same tensor layout but 394 projections changed from Q8_0 to BF16; it retained 598 F32 and 56 MXFP4 tensors. The initial fix was therefore a type/dispatch change rather than a new architecture or blanket conversion.

- Extract a reusable weight binder; validate tensor type, shape, consistency and required presence. Accept BF16 or Q8_0 for the supported projection layout; keep the MTP sidecar Q8_0-only.
- Extend weight planning/upload for direct BF16 rows and fused projections without requantizing BF16 weights.
- Add BF16 embedding, projection, activation, and draft-head paths; dispatch based on actual matrix representation.
- Extend GEMV/GEMM paths, GDP/MQA, dense and latent/shared expert projections, and the MTP path.
- Add synthetic GGUF fixtures, BF16 projection and MTP-specific GPU tests. Existing Q8_0 path remains supported.

## 2. Mixed WMMA prefill and profiling

Original change: `25dbb652f58a16fa23f4d90330bfb5e9ee951e93`.

- Add a mixed BF16 WMMA prefill path for supported projection shapes.
- Add opt-in GPU phase sampling and activation-density instrumentation used to identify bandwidth and projection bottlenecks.
- Extend stream-kernel tests to cover the new paths.
- Profiling showed that projection and vocabulary output-head traffic were important optimization targets. Experimental paths were evaluated separately rather than enabled indiscriminately.

## 3. Bit-preserving packed BF16 projections and output head

Original change: `1422a2920719a072789ed2f09cf261f310ec22e0`.

- Add packed BF16 matrix representation, with per-stripe exponent base, packed exponent/mantissa components, raw fallback, and round-trip checks.
- Enable optional packed output-head and selected projection kernels. The raw BF16 representation remains available; this is a reversible memory-layout optimization, not new model quantization.
- Add optional BF16 sparse-down and GDP paths; they were disabled in the reference startup configuration.
- Expand real-matrix microbenchmarks, stream-kernel and wait/dispatch tests.

## Code layout

All changes live under `src/models/nemochonk_nano/`.

| Area | Main files |
| --- | --- |
| Format validation | nemochonk_weights.cpp, nemochonk_weights.hpp, nemochonk_weights_binder.hpp, nemochonk_probe.cpp |
| Loading, scheduling, inference dispatch | nemochonk_engine.cpp, nemochonk_engine.hpp |
| GPU kernels | hip/nemochonk_kernels.*, hip/nemochonk_draft_head.*, hip/nemochonk_prefill.*, hip/nemochonk_mega_gdp.*, hip/nemochonk_mega_misc.*, hip/nemochonk_sparse_gemv.* |
| Tests and build registration | extension.cmake, tests/nemochonk_gguf_builder.hpp, tests/nemochonk_probe_test.cpp, tests/nemochonk_stream_kernels_test.cpp, tests/nemochonk_waits_test.cpp |
| Microbenchmarks | tests/bench/nemochonk_gemv_bench.cpp |

The patch makes no changes to Gufo's other model architectures. Support for native BF16 GGUF projections is distinct from direct inference from original safetensors; no safetensors loader is added by this patch.
