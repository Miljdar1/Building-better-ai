# Building-better-ai

Open-source AI projects focused on local inference, performance optimization, hardware acceleration, and practical AI engineering. Sharing implementations, benchmarks, experiments, and reproducible solutions with the community.

## Projects

| Project | Status | Supported target |
| --- | --- | --- |
| [Gufo NemoChonk BF16](projects/gufo-nemochonk-bf16/) | Release candidate v2 | Ubuntu 26.04, AMD gfx1151, 128 GB unified-memory class |

### Gufo NemoChonk BF16

Native BF16 inference and MTP optimizations for the exact validated NemoChonk Nano 95B-A7B Preview UD-Q8_K_XL plus Q8_0 MTP checkpoint. The installer builds Gufo from pinned upstream source, downloads the reference checkpoint directly from Hugging Face, verifies all model files, and runs GPU tests and a local inference smoke test.

**[Download Gufo installer ZIP](downloads/gufo-nemochonk-installer-v2.zip?raw=true)**

Extract the entire ZIP, open the extracted folder and run `install.sh`. If the desktop does not execute shell scripts on double-click, run `bash install.sh` in that folder. No preinstalled Gufo is required. The reference hardware, ROCm requirements, detailed instructions, benchmarks and validation limitations are described in the [project README](projects/gufo-nemochonk-bf16/README.md).

**Release-candidate notice:** the original source changes and reference model were validated; the new installer has passed offline tests but has not yet completed a fresh end-to-end installation on target hardware.

## Feedback and contributions

Bug reports, reproducibility results, suggestions and improvements are welcome. Use the repository's **Issues** tab for feedback and **Pull requests** for proposed changes. See [CONTRIBUTING.md](CONTRIBUTING.md) for what to include and how to avoid sharing private diagnostic data. Please do not report unverified hardware/model combinations as supported.

## Licensing

The repository-level license applies to original repository-level content. Each project retains its own applicable license and upstream notices. No model weights or private datasets are distributed.

## Measured Inference Performance

Benchmarks measured on an HP Z2 Mini G1a with AMD Ryzen AI Max+ PRO 395, Radeon 8060S and 128 GB unified memory, running Ubuntu and Gufo.

- Model: Mistral NemoChonk Nano 95B-A7B
- Quantization: UD-Q8_K_XL
- MTP: Q8_0
- Reasoning budget: 8,192 tokens

| Context | Prefill (tok/s) | Decode (tok/s) | MTP acceptance |
|---:|---:|---:|---:|
| 32K | 360.77 | 55.80 | 72.52% |
| 64K | 364.73 | 53.93 | 68.75% |
| 128K | 359.43 | 49.93 | 56.46% |
| 192K | 348.22 | 56.30 | 74.23% |

These are measured results, not guaranteed performance. Actual throughput depends on hardware, runtime configuration, context length and workload.
