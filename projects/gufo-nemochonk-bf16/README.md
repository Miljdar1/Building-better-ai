# Gufo: native BF16 support and inference optimizations for NemoChonk Nano

Unofficial, source-only extension to [Gufo](https://github.com/gufo-org/gufo), based on the original Gufo 0.45.0 development tree. It adds native BF16 projection support for compatible NemoChonk Nano GGUF checkpoints on AMD HIP (tested on RDNA 3.5 / gfx1151), including MTP and optional bit-preserving BF16 packing.

This repository does not contain model weights, adapters, training data, binaries, or private configuration. The installer downloads only the verified reference checkpoint from Hugging Face; model files are never bundled.

## What changed

- Accept a consistent BF16 projection layout alongside the existing Q8_0 path instead of rejecting a native BF16 GGUF.
- Load BF16 projection matrices and embeddings directly; retain the existing MXFP4 expert representation and F32 tensors.
- Add BF16 projection and MTP draft-head kernels, prefill dispatch, and HIP tests.
- Add mixed WMMA prefill, GPU profiling, and optional packed BF16 output-head and projection kernels.
- Preserve original BF16 weight bits in the packing representation, with raw fallback for non-packable stripes. This is not a claim that an entire inference run is bit-identical across all kernels or that the entire checkpoint is BF16.
- Keep experimental sparse and GDP paths opt-in.

The tested format was NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL GGUF (two shards, BF16 dense projections, MXFP4 experts) with a compatible Q8_0 MTP sidecar. No claims are made for arbitrary GGUF files, model architectures, GPU generations, or original safetensors inference.

## Quick start

**For Ubuntu 26.04 on AMD gfx1151 with 128 GB unified memory.**

1. Download the release ZIP from the project on GitHub, then extract its entire folder.
2. Open the extracted folder and double-click `install.sh` (select **Run as Program** if your file manager asks). The installer opens a terminal for any administrator prompt and displays its graphical interface.
3. Leave **Download verified model (recommended)** selected, review the model license, confirm the license checkbox, and click **Install**. The default settings and missing-dependency installation option are already selected.
4. When installation and its real inference test have passed, open the generated `Start Gufo.desktop` or `start.sh` in the installation directory. Gufo will serve the tested model locally.

Some Linux file managers deliberately refuse to execute downloaded shell scripts or strip executable permissions. If a double-click opens an editor instead, open a terminal in the extracted folder and run:

```bash
bash install.sh
```

Do not run the installer as root. You may be asked for your sudo password to install missing system dependencies. No model or speed setting is required for the default workflow.

**Release candidate:** the source patch and reference model were historically tested. The new installer has passed offline unit tests and the exact file/hash checks, but the complete end-to-end installer validation on target hardware is not yet recorded. The installer itself must finish its build, GPU tests and real inference test before it marks installation complete.

## Details

### 1. Prerequisites

- Ubuntu 26.04 x86_64, working AMD ROCm/HIP driver and `gfx1151` device with access to `/dev/kfd`.
- At least 112 GiB visible total RAM and 80 GiB currently available memory
  (conservative installer policy for the tested 128 GB configuration, not a universal model minimum).
- The reference checkpoint plus MTP occupies **61,555,252,480 bytes (61.56 GB)**. Allow at least 80 GiB
  free for a fresh recommended install (more for build caches, staging, failed runs or other models).
- Internet access to GitHub, configured Ubuntu/APT repositories, crates.io,
  PyPI if the HF CLI needs installing, and Hugging Face. No `curl | bash`.
- Python 3; Tkinter is required only for the GUI.
- Administrator access is required only if you choose to install missing system packages.
  The installer does not install or replace kernel drivers, add package repositories,
  change group permissions or alter memory-lock limits. Configure those first if required.
- Review upstream's [source-build instructions at the pinned base](https://github.com/gufo-org/gufo/blob/1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9/docs/install/source.md)
  and [AMD ROCm setup documentation](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/).

### 2. Launch options

Download or clone the project and enter the directory containing `install.sh`.
On desktop Linux the script may be launchable directly after marking it executable;
some file managers open shell scripts in a text editor instead. Use the dependable
terminal command in that case. The terminal should remain open for any sudo prompts. When launched without a terminal, the bootstrap tries an installed terminal emulator automatically.

```bash
chmod +x install.sh
./install.sh
```

No arguments opens the GUI when a display is available. If Tkinter is missing,
the bootstrap asks before installing it from APT on the supported Ubuntu version.
It never requests root for the whole installer. Without a graphical session,
use the terminal instructions below.

Read-only hardware check (requires rocminfo already installed):

```bash
bash install.sh --check
```

### 3. Reference model and configuration

| Mode | Description |
| --- | --- |
| Recommended | The exact tested Unsloth NemoChonk Nano 95B-A7B Preview UD-Q8_K_XL checkpoint (two shards) and Q8_0 MTP sidecar. The download is pinned to HF revision 230bd63684ec5070de38c6feecec8ce2767de429; all three files are checked against the stored size and SHA-256. |
| Existing | Reuse the exact same reference files without downloading. Select the first shard and required Q8_0 MTP sidecar. The second shard must be next to the first. All three filenames, sizes and full SHA-256 digests must match the manifest. Unverified files are rejected. |

No other model, quantization, alternative MTP or architecture can be selected in this release. The free-form custom download mode has been removed.

Reference model card and license: [Hugging Face](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF).
The installer downloads only the files selected, never the full multi-quantization repository.
Review the model license before checking the download confirmation. If the repository requires
authentication or gated access, obtain the exact pinned reference files yourself via Hugging Face and select Existing.
The installer does not ask for or save tokens.

The default context is 32,768 tokens, with optional 65,536, 131,072 and 196,608
settings tested historically on the reference hardware. Only the four historically tested context values are exposed. Start conservatively.
Default build concurrency is two jobs. Context and job settings are hidden under Advanced settings by default.

The default installation directory is `~/.local/share/gufo-nemochonk-bf16`.
Select a new directory (or one previously created by this exact installer);
an unrecognized existing folder will not be modified. The GUI selects APT installation of missing packages by default; uncheck it if the dependencies are already installed or you do not want system changes. The confirmation dialog and sudo are required before system package changes. APT prompts may appear in the terminal.

### 4. What the installer does automatically

1. Checks the operating system, visible memory, available memory and disk space.
2. Creates an isolated, marked installation directory and locks it against simultaneous installs.
3. Checks the required APT packages; with explicit consent, installs missing packages using
   the configured repositories. Verifies access to the HIP GPU and presence of `gfx1151`.
4. Creates a separate build directory, fetches only the pinned public Gufo commit
   `1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9`, and verifies its commit hash.
5. Validates the bundled patch SHA-256, checks patch applicability, applies the patch,
   and runs `git diff --check`.
6. Compiles the NemoChonk extension with HIP, CMake, Ninja and the saved build settings.
7. Runs the relevant `nemochonk_nano.*` tests.
8. Downloads the selected HF files using the official `hf download` CLI.
   If the CLI is not available, installs huggingface_hub 1.2.2 in an isolated user venv.
   Both model modes require exact filename, file size, GGUF header/shard checks and full SHA-256 verification of both reference shards and the mandatory MTP sidecar. Other GGUF files are rejected before launch.
9. Starts the built server on a temporary loopback-only port, checks the expected model
   identity and requests a short text response. Stops only the test process it started.
10. Only if the previous steps succeed, writes `start.sh`, `Start Gufo.desktop`
    and installation metadata. It does not leave a server running.

Output is displayed in the installer. If an error occurs, it stops rather than declaring
success. Partial builds and downloads remain in the dedicated directory for inspection;
Hugging Face's local metadata may allow interrupted downloads to resume.

### 5. Run the installed server

Open `Start Gufo.desktop` in the installation directory (your desktop may require
marking it trusted) or execute:

```bash
bash "$HOME/.local/share/gufo-nemochonk-bf16/start.sh"
```

The launcher binds only to `127.0.0.1:8081`, with one session, reasoning budget 8192
and both packed BF16 paths enabled. Check the OpenAI-compatible server:

```bash
curl --fail http://127.0.0.1:8081/v1/models
```

Optional runtime overrides:

```bash
CONTEXT=196608 PORT=8082 bash "$HOME/.local/share/gufo-nemochonk-bf16/start.sh"
```

Stop normally with Ctrl+C in the server terminal. Other servers are not stopped or
modified. If the selected port is occupied, stop the conflicting process yourself
or choose another port; do not kill unrelated processes.

### 6. Terminal-only installation (optional)

```bash
# Download the verified reference model.
bash install.sh --cli --mode recommended --allow-apt --accept-license

# Reuse identical reference files already on your system.
bash install.sh --cli --mode existing \
  --model /absolute/path/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  --mtp /absolute/path/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --allow-apt --accept-license
```

The first shard must be accompanied by the second shard in the same directory. The MTP file is required and may be in a different directory. If all packages are already installed, omit `--allow-apt`. Use `bash install.sh --help` for options.

### 7. Updates and uninstall

For an updated installer package, inspect its changes and run its installer again in a directory owned by the same compatible installer version. The v2 candidate will refuse a v1-marked directory; use a separate directory. It creates a new isolated build
and switches the generated launcher only on successful completion. Prior builds
are retained, not automatically removed; do not manually remove a build referenced
by `installation.json`. Model downloads are reused where suitable.

To uninstall, stop your server, review the dedicated installation directory and
remove only that directory manually. This removes its build copies, model downloads,
launchers and private HF venv. Existing model files outside it are never removed.
System packages (potentially shared by other applications) are intentionally not uninstalled.

### 8. Troubleshooting and manual installation

- **Hardware/device error:** check that the supported AMD GPU is exposed with `rocminfo` and that `/dev/kfd`
  is accessible. Do not bypass device permissions or lower security settings to force installation.
- **Memory error:** close other large workloads; the installer does not terminate them for you.
- **APT error:** check package availability and the supported ROCm development environment.
  The installer will not add unsigned or third-party repositories.
- **Download error:** check disk space/network access/model license; retry using the same installation folder.
- **Hash mismatch:** never run the suspect file; investigate the failure and remove only the affected file after review.
- **Model load error:** verify all three exact reference model hashes; no other GGUF variants are eligible.
- **Smoke test failure:** review the local `smoke-test.log`; no new launcher is activated.
- **Installer validation:** run `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -v`.

For experienced developers, the manual [build and runtime guide](docs/BUILD.md) shows the original patch workflow for the tested reference checkpoint; the installer is the recommended path. See [implementation notes](docs/IMPLEMENTATION.md)
and [historical tests and benchmarks](docs/VALIDATION.md).

### 9. Privacy and release scope

There is no analytics, log upload or remote control component. Installation
naturally contacts upstream GitHub, package registries and Hugging Face for downloads.
Installer output and smoke-test logs remain local and may contain local paths.
Review them before sharing. The repository distributes no models, training data,
private configuration, local histories or compiled binaries. Existing software
and repositories are not modified by the installer.

## License

The Gufo modifications are provided under the upstream MIT terms. Preserve the upstream LICENSE, NOTICE and applicable third-party notices when redistributing the patched source. Model files are not distributed here and are subject to their own terms. This is an independent contribution, not an official Gufo release.
