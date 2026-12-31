# Historical verification and benchmarks

These measurements are from the original development and validation sessions on a single AMD Radeon 8060S (gfx1151) system with 128 GB unified memory. They are not a general performance guarantee. No new hardware benchmark has been run while assembling this release package.

## Functional tests

Historical HIP test log: 9/9 passed (text, stream kernels, two stream-queue cases, recurrence, waits, coupled, activations and indexer). The later test log explicitly records both added BF16 projection and BF16 MTP tests as passed. These are separate runs, not a claim that an entire Gufo test matrix passed in one final run.

The final reference configuration loaded both compatible GGUF shards and a Q8_0 MTP sidecar. Long-context retrieval/stability tests were reported as passed at 32k, 64k, 128k and 192k context with 32,768, 65,536, 131,072 and 196,608 tokens respectively. At the 192k setting, reported available RAM was 38.63 GiB and swap was 0. The historical measurements below were recovered from the development conversation; raw long-context result logs were not located for this release package.

| Context setting (tokens) | Prefill (tokens/s) | Decode (tokens/s) | MTP acceptance |
| ---: | ---: | ---: | ---: |
| 32,768 | 360.77 | 55.80 | 72.52% |
| 65,536 | 364.73 | 53.93 | 68.75% |
| 131,072 | 359.43 | 49.93 | 56.46% |
| 196,608 | 348.22 | 56.30 | 74.23% |

Reference launch used one session and a reasoning budget of 8,192. These are reported runtime measurements, not an independently replicated standardized benchmark.

## Real output-head microbenchmark

The retained raw microbenchmark log measured the real BF16 output matrix (262,144 × 3,072, 1,610,612,736 bytes). Of 3,145,728 stripes, 3,057,187 (97.19%) were packable. Estimated ideal read traffic reduction: 24.10%. Round-trip verification passed; packed and raw logits were bitwise equal in all seven measured cases.

| Batch rows | Raw (µs) | Packed (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | 6693.8 | 5808.8 | 1.152x |
| 2 | 6748.7 | 5801.8 | 1.163x |
| 3 | 6646.8 | 6055.1 | 1.098x |
| 4 | 6676.9 | 6095.5 | 1.095x |
| 5 | 6670.3 | 6157.9 | 1.083x |
| 6 | 6702.0 | 6269.4 | 1.069x |
| 7 | 6716.1 | 6381.7 | 1.052x |

Output-head kernel speedup must not be interpreted as end-to-end decode speedup. No exact quality equivalence for the entire model is asserted by the kernel benchmark.

## Release verification

The patch was exported from the committed source delta, not a working-tree copy. Before publication, apply it to the exact upstream base, check the result against the original final tracked source, review the code for sensitive content, and reproduce the full build and relevant tests on a clean machine where possible. Other GPUs, operating systems, model variants and newer Gufo revisions remain unverified.

Package assembly checks performed: the exported patch applied cleanly against a source archive of the pinned base; all 23 changed files matched the committed final version byte-for-byte; `git diff --check` passed. The startup helper passed shell syntax checking and argument forwarding against a stub executable. A focused identifier/secret-pattern scan found no personal identifiers or matching credentials in the new code patch, new documentation or helper. This scan is not a comprehensive security audit. Unmodified upstream legal notices are preserved.

## Restricted installer candidate v2

- 22 offline Python unit tests passed. This includes rejection of unregistered model options, altered same-size GGUF weights, incorrect MTP weights, missing shards, wrong filename, missing MTP, malformed headers, unowned directory protection, low-memory stop, license confirmation, safe launcher quoting and a mocked pipeline proving no launcher is activated after a failed inference test.
- All three actual original reference model files independently passed both file-size and complete SHA-256 verification against the pinned download manifest. The original GGUF header checks also passed.
- The original 23-file patch remains byte-for-byte unchanged.
- No other model, quantization or alternative MTP is selectable; existing files must be bit-for-bit identical to the tested reference files.
- The complete installer workflow, fresh compilation, real GPU tests and inference smoke test still need execution on target hardware. The active model workload was not interrupted during packaging.

The source patch includes opt-in experimental kernel branches from the original commits; the restricted installer and launcher explicitly keep those paths disabled.
