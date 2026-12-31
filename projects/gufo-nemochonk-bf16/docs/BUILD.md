# Build and runtime

## Tested environment

- Linux, Ubuntu 26.04.1 LTS; AMD Ryzen AI Max+ PRO 395 / Radeon 8060S, RDNA 3.5 (gfx1151); 128 GB unified memory.
- HIP 7.1.52801, Clang 21.1.8 for HIP; GNU host C/C++ compiler; CMake with Ninja.
- Gufo upstream build dependencies, including Rust/Cargo, ICU, pkg-config, OpenSSL, WebP, Opus, UUID and the appropriate ROCm development headers/libraries. Follow upstream build instructions for the exact dependency installation appropriate to your distribution.
- Tested build configuration: RelWithDebInfo; only the nemochonk_nano extension; HIP enabled; build tools off; HIP ccache off.

## Apply the patch manually

Use a fresh checkout of the exact public upstream revision, not a production tree.

```bash
git clone https://github.com/gufo-org/gufo.git gufo-bf16
cd gufo-bf16
git checkout --detach 1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9
git switch -c feat/nemochonk-native-bf16
git apply --check /path/to/patches/nemochonk-native-bf16.patch
git apply /path/to/patches/nemochonk-native-bf16.patch
git diff --check
```

## Compile

From the patched Gufo checkout, using a correctly installed HIP toolchain:

```bash
cmake -S . -B build/nemochonk-bf16 -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 \
  -DCMAKE_HIP_COMPILER="$(command -v clang++)" \
  -DGUFO_EXTENSIONS=nemochonk_nano \
  -DGUFO_BUILD_TOOLS=OFF -DGUFO_CCACHE_HIP=OFF \
  -DBUILD_TESTING=OFF
cmake --build build/nemochonk-bf16 --parallel
```

Ensure the selected clang++ is the ROCm-compatible HIP compiler (Clang 21 in the tested setup). The command is reconstructed from saved build-cache options; it has not been rerun from a clean machine for this release package.

## Tests

Use a separate directory. Repeat the configuration above with `-B build/nemochonk-bf16-tests -DBUILD_TESTING=ON` instead of the corresponding options, then:

```bash
cmake --build build/nemochonk-bf16-tests --parallel
ctest --test-dir build/nemochonk-bf16-tests -R '^nemochonk_nano\.' --output-on-failure
```

GPU tests require a compatible HIP device. Do not interrupt a running inference service to execute them.

## Run the verified reference model

The guided installer is the recommended path; it verifies the complete SHA-256
and size of both reference shards and the required Q8_0 MTP sidecar. See
[the manifest](../model-manifest.json). No other model variant is supported by this release.

After using the installer, launch its generated `start.sh`. The server is
loopback-only. See the repository [README](../README.md) for the complete process,
model verification and local health check.

The production reference setup used an unlimited memlock limit for pinned
allocations; check `ulimit -l` if Gufo warns about pinning, and follow the
operating system documentation rather than disabling memory protections globally.
