#!/usr/bin/env python3
"""Standalone, source-only Linux installer. No network or writes at import time."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import queue
import re
import shlex
import shutil
import struct
import socket
import time
import urllib.request
import urllib.error
import uuid
import subprocess
import sys
import tempfile
import threading

PACKAGE = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/gufo-org/gufo.git"
BASE = "1abc9bf4a63a2d77bbb57a6de5de0ca311fc0cf9"
PATCH = PACKAGE / "patches/nemochonk-native-bf16.patch"
PATCH_SHA = "64cadf7a7a15b20b7ea47bac8de2673f6b207b809d62abed892b81efeaf1c165"
MANIFEST = json.loads((PACKAGE / "model-manifest.json").read_text())
DEFAULT_ROOT = Path.home() / ".local/share/gufo-nemochonk-bf16"
MARKER = "gufo-nemochonk-bf16-installer-v2"
GIB = 1024**3
APT = ("build-essential", "git", "cmake", "ninja-build", "pkg-config",
       "python3-venv", "libicu-dev", "libssl-dev", "libwebp-dev",
       "libopus-dev", "uuid-dev", "ffmpeg", "libhipblas-dev",
       "libhipblaslt-dev", "librocblas-dev", "libhipcub-dev", "librocprim-dev",
       "librocwmma-dev", "libxrt-dev", "hipcc", "rocminfo", "clang-21",
       "rustc", "cargo", "rocm-dev", "libamdhip64-dev", "libamd-comgr-dev", "rocm-device-libs-21")
class InstallError(RuntimeError):
    pass

def require(condition, message):
    if not condition:
        raise InstallError(message)

def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def run(args, log=print, cwd=None, env=None):
    # argv only; no shell, no command interpolation, no credential arguments.
    log("$ " + shlex.join(map(str, args)))
    with subprocess.Popen(list(map(str, args)), cwd=cwd, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as p:
        for line in p.stdout:
            log(line.rstrip())
        code = p.wait()
    require(code == 0, f"Command failed (exit {code}): {args[0]}")

def capture(args):
    p = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=45)
    require(p.returncode == 0, f"{args[0]} failed; check the toolchain or device access.")
    return p.stdout

def system_info():
    values = {}
    for line in Path("/etc/os-release").read_text().splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            values[key] = val.strip('"')
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("MemTotal", "MemAvailable"):
            mem[key] = int(value.split()[0]) * 1024
    return values, mem

def platform_check(log):
    require(sys.platform == "linux" and os.uname().machine == "x86_64",
            "Only x86_64 Linux is supported.")
    require(os.geteuid() != 0, "Run as an ordinary user, not root.")
    distro, mem = system_info()
    require(distro.get("ID") == "ubuntu" and distro.get("VERSION_ID") == "26.04",
            "Validated installer target: Ubuntu 26.04 only.")
    require(mem["MemTotal"] >= 112 * GIB,
            "This release targets the tested 128 GB unified-memory class (at least 112 GiB visible).")
    log(f"Ubuntu 26.04; RAM total {mem['MemTotal']/GIB:.1f} GiB; available {mem['MemAvailable']/GIB:.1f} GiB")
    return mem

def installed(package):
    p = subprocess.run(["dpkg-query", "-W", "-f=${db:Status-Status}", package],
                       capture_output=True, text=True)
    return p.returncode == 0 and p.stdout == "installed"

def dependencies(log, allow_apt):
    missing = [p for p in APT if not installed(p)]
    if missing:
        log("Missing packages: " + ", ".join(missing))
        require(allow_apt, "Missing system dependencies. Explicitly allow apt installation and retry.")
        require(sys.stdin.isatty(), "Run the installer from a terminal for sudo authentication.")
        log("Installing listed packages using configured Ubuntu/APT repositories only.")
        run(["sudo", "apt-get", "update"], log)
        run(["sudo", "apt-get", "install", "--no-install-recommends", "-y", "--", *missing], log)
    for tool in ("git", "cmake", "ninja", "ctest", "cargo", "rustc", "rocminfo", "clang++-21"):
        require(shutil.which(tool), f"Missing executable: {tool}")
    # No new driver repositories, kernel modules, group membership or system limits are changed.
    require(Path("/dev/kfd").exists() and os.access("/dev/kfd", os.R_OK | os.W_OK),
            "Cannot access /dev/kfd. Configure ROCm/device permissions using AMD documentation first.")
    info = capture(["rocminfo"])
    require(re.search(r"^\s*Name:\s+gfx1151\s*$", info, re.M),
            "The validated AMD gfx1151 GPU was not detected. Other GPU targets are not supported by this installer.")
    log("GPU target: gfx1151")

def clean_absolute(value):
    p = Path(value).expanduser()
    require(p.is_absolute(), "Installation directory must be absolute.")
    require(not any(ord(c) < 32 or ord(c) == 127 for c in str(p)), "Control characters in paths are not supported.")
    return p

def prepare_root(value):
    root = clean_absolute(value)
    require(not root.is_symlink(), "Installation directory must not be a symlink.")
    if root.exists():
        require(root.is_dir(), "Installation path is not a directory.")
        marker = root / ".installer-owned"
        require(marker.is_file() and not marker.is_symlink() and marker.read_text() == MARKER,
                "Choose a new directory; this installer will not modify an unowned directory.")
    else:
        root.mkdir(parents=True, mode=0o700)
        (root / ".installer-owned").write_text(MARKER)
    require(root.stat().st_uid == os.getuid(), "Installation directory must be owned by you.")
    return root

def owned_dir(root, name):
    p = root / name
    require(not p.is_symlink(), f"Unexpected symlink: {name}")
    p.mkdir(mode=0o700, exist_ok=True)
    require(p.is_dir() and p.stat().st_uid == os.getuid(), f"Unsafe directory: {name}")
    return p

def validate_gguf(path):
    # Reference first shards/sidecars start with architecture; later shards only carry split metadata.
    require(path.is_file(), f"Missing model file: {path.name}")
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    with path.open("rb") as f:
        header = f.read(24)
        require(len(header) == 24 and header[:4] == b"GGUF", f"Not a GGUF file: {path.name}")
        version, tensors, fields = struct.unpack("<IQQ", header[4:])
        require(version == 3 and tensors > 0 and fields > 0, "Unsupported GGUF header.")
        def read(n):
            b = f.read(n)
            require(len(b) == n, "Truncated GGUF metadata.")
            return b
        def string():
            n = struct.unpack("<Q", read(8))[0]
            require(n <= 1024, "Unexpected GGUF metadata layout.")
            return read(n).decode("utf-8", errors="replace")
        if match and int(match[2]) > 1:
            require(fields <= 16, "Unexpected secondary shard metadata.")
            values = {}
            for _ in range(fields):
                key = string()
                ty = struct.unpack("<I", read(4))[0]
                require(ty in (2, 4, 5), "Unsupported secondary shard metadata type.")
                fmt = {2:"<H",4:"<I",5:"<i"}[ty]
                values[key] = struct.unpack(fmt, read(struct.calcsize(fmt)))[0]
            require(values.get("split.no") == int(match[2])-1
                    and values.get("split.count") == int(match[3]), "Secondary shard index/count mismatch.")
        else:
            require(string() == "general.architecture" and read(4) == struct.pack("<I", 8)
                    and string() == "nemochonk", "Only verified NemoChonk-style GGUF headers are accepted.")
    # Gufo's own weight binder validates complete tensor, type and layout compatibility at load time.

def check_reference_files(files, log, verify_hashes):
    require(len(files) == len(MANIFEST["files"]), "Exactly two reference model shards and the MTP file are required.")
    for path, spec in zip(files, MANIFEST["files"]):
        require(path.is_file() and not path.is_symlink(), f"Missing or symlinked reference file: {path.name}")
        require(path.name == PurePosixPath(spec["path"]).name,
                f"Expected reference filename: {PurePosixPath(spec['path']).name}")
        require(path.stat().st_size == spec["bytes"], f"Size mismatch: {path.name}")
        validate_gguf(path)
        if verify_hashes:
            log(f"SHA-256 verifying {path.name} (may take several minutes)")
            require(sha256(path) == spec["sha256"], f"SHA-256 mismatch: {path.name}. Do not load this file.")
    return files[0], files[2]

def existing_files(model, mtp, log=print, verify_hashes=True):
    require(model and mtp, "Select the first reference shard and the required reference MTP sidecar.")
    first = clean_absolute(str(Path(model).expanduser().absolute()))
    side = clean_absolute(str(Path(mtp).expanduser().absolute()))
    second = first.parent / PurePosixPath(MANIFEST["files"][1]["path"]).name
    return check_reference_files([first,second,side],log,verify_hashes)

def ensure_hf(root, log):
    # Isolated CLI install, no system Python modifications. Existing CLI is used if available.
    existing = shutil.which("hf")
    if existing:
        return Path(existing)
    venv = root / "hf-venv"
    require(not venv.is_symlink(), "Unsafe venv path.")
    if not venv.exists():
        run([sys.executable, "-m", "venv", venv], log)
    require((venv / "bin/python").is_file(), "Incomplete HF venv; rename it and retry.")
    run([venv / "bin/python", "-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple", "huggingface_hub==1.2.2"], log)
    require((venv / "bin/hf").is_file(), "HF CLI was not installed.")
    return venv / "bin/hf"

def ensure_space(path, need):
    available = shutil.disk_usage(path).free
    require(available >= need,
            f"Not enough free disk space: {available/GIB:.1f} GiB available, {need/GIB:.1f} GiB required.")

def verify_reference(target, log):
    return check_reference_files([target.joinpath(*PurePosixPath(x["path"]).parts)
                                  for x in MANIFEST["files"]],log,True)

def model_download(root, config, log):
    if config.mode == "existing":
        # Existing files are read-only and must match the exact tested reference SHA-256.
        return existing_files(config.model,config.mtp,log,True)
    require(config.mode == "recommended", "Unsupported model selection.")
    repo, revision = MANIFEST["repo"], MANIFEST["revision"]
    paths = [x["path"] for x in MANIFEST["files"]]
    models = owned_dir(root, "models")
    identifier = hashlib.sha256((repo+"@"+revision).encode()).hexdigest()[:20]
    target = owned_dir(models, identifier)
    require(not any(p.is_symlink() for p in target.rglob("*")), "Unexpected symlink in managed model storage.")
    missing = sum(x["bytes"] for x in MANIFEST["files"] if
                  not (target/x["path"]).is_file() or (target/x["path"]).stat().st_size != x["bytes"])
    ensure_space(root, missing + 8*GIB)
    cli = ensure_hf(root, log)
    env = os.environ.copy()
    env.update(HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_ENDPOINT="https://huggingface.co")
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    run([cli, "download", repo, *paths, "--revision", revision, "--local-dir", target], log, env=env)
    return verify_reference(target,log)

def build(root, log, jobs):
    stages = owned_dir(root, "builds")
    stage = Path(tempfile.mkdtemp(prefix="release-", dir=stages))
    source = stage / "source"
    source.mkdir()
    require(sha256(PATCH) == PATCH_SHA, "Bundled patch integrity check failed.")
    # Fetch exactly one public upstream commit, not a moving branch.
    run(["git", "init", "--quiet", source], log)
    run(["git", "-C", source, "remote", "add", "origin", UPSTREAM], log)
    git_env = os.environ.copy()
    # Public clone must not use configured credential helpers or prompts.
    git_env.update(GIT_TERMINAL_PROMPT="0", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL="/dev/null")
    run(["git", "-C", source, "-c", "credential.helper=", "fetch", "--depth=1", "origin", BASE], log, env=git_env)
    run(["git", "-C", source, "checkout", "--detach", "FETCH_HEAD"], log, env=git_env)
    require(capture(["git", "-C", str(source), "rev-parse", "HEAD"]).strip() == BASE,
            "Upstream commit verification failed.")
    run(["git", "-C", source, "apply", "--check", PATCH], log)
    run(["git", "-C", source, "apply", PATCH], log)
    run(["git", "-C", source, "diff", "--check"], log)
    work = source / "build" / "community"
    run(["cmake", "-S", source, "-B", work, "-G", "Ninja",
         "-DCMAKE_BUILD_TYPE=RelWithDebInfo", "-DENGINE_ENABLE_HIP=ON",
         "-DCMAKE_HIP_ARCHITECTURES=gfx1151",
         "-DCMAKE_HIP_COMPILER="+shutil.which("clang++-21"),
         "-DGUFO_EXTENSIONS=nemochonk_nano", "-DGUFO_BUILD_TOOLS=OFF",
         "-DCARGO_EXECUTABLE=/usr/bin/cargo", "-DRUSTC_EXECUTABLE=/usr/bin/rustc",
         "-DGUFO_CCACHE_HIP=OFF", "-DBUILD_TESTING=ON"], log)
    run(["cmake", "--build", work, "--parallel", str(jobs)], log)
    run(["ctest", "--test-dir", work, "-R", r"^nemochonk_nano\.",
         "--no-tests=error", "--output-on-failure"], log)
    executable = work / "gufo"
    require(executable.is_file() and os.access(executable, os.X_OK), "Build did not produce an executable.")
    return executable

def smoke_test(root, executable, model, mtp, context, log):
    # A conservative memory check before loading a real model.
    _, mem = system_info()
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", model.name)
    files = ([model.parent / f"{match[1]}-{n:05d}-of-{int(match[3]):05d}.gguf"
              for n in range(1,int(match[3])+1)] if match else [model])
    require(mtp is not None, "The tested Q8_0 MTP sidecar is required.")
    files.append(mtp)
    required = max(80*GIB, sum(p.stat().st_size for p in files)+16*GIB)
    require(mem["MemAvailable"] >= required,
            f"At least {required/GIB:.1f} GiB available RAM required for the inference smoke test. Close heavy workloads and retry.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    model_id = "gufo-smoke-" + uuid.uuid4().hex
    env = os.environ.copy()
    env.update(GUFO_BF16_PROFILE="0", GUFO_BF16_GDP_MEGA="0", GUFO_BF16_DENSITY="0",
               GUFO_BF16_SPARSE_DOWN="0", GUFO_BF16_PACKED_HEAD="1", GUFO_BF16_PACKED_PROJECTIONS="1")
    # No proxy, telemetry, external request, or arbitrary user prompt.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    args = [str(executable), "serve", "llm", "--model", str(model)]
    args += ["--mtp-model", str(mtp)]
    args += ["--context", str(context), "--sessions", "1", "--host", "127.0.0.1",
             "--port", str(port), "--served-model-name", model_id, "--think", "off",
             "--reasoning-budget", "8192"]
    log("Starting isolated loopback-only inference smoke test.")
    report = root/"smoke-test.log"
    fd, temporary_log = tempfile.mkstemp(prefix=".smoke-",dir=root)
    os.replace(temporary_log,report)
    with os.fdopen(fd,"w") as out:
        with subprocess.Popen(args, stdout=out, stderr=subprocess.STDOUT, env=env) as proc:
            try:
                deadline = time.monotonic()+600
                endpoint = f"http://127.0.0.1:{port}"
                ready = False
                while time.monotonic() < deadline:
                    require(proc.poll() is None, "Smoke-test process exited; inspect smoke-test.log.")
                    try:
                        with opener.open(endpoint+"/v1/models",timeout=3) as response:
                            models = json.load(response)
                        ready = any(x.get("id")==model_id for x in models.get("data",[]))
                        if ready:
                            break
                    except (urllib.error.URLError, OSError, ValueError):
                        pass
                    time.sleep(2)
                require(ready and proc.poll() is None, "Smoke-test server did not become ready.")
                request=urllib.request.Request(endpoint+"/v1/chat/completions",
                    data=json.dumps({"model":model_id,"messages":[{"role":"user","content":"Reply with a short greeting."}],
                                     "max_tokens":64,"temperature":0}).encode(),
                    headers={"Content-Type":"application/json"})
                with opener.open(request,timeout=180) as response:
                    result=json.load(response)
                require(result.get("model")==model_id, "Unexpected smoke-test response model.")
                choices=result.get("choices",[])
                require(bool(choices) and bool((choices[0].get("message",{}).get("content") or "").strip()),
                        "Smoke-test response did not contain generated text.")
                log("PASS: local model loaded and generated text.")
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=30)
    log("Smoke-test process stopped; no server left running.")

def atomic_text(path, content, mode=0o600):
    fd, temp = tempfile.mkstemp(prefix=".new-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(temp, mode)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)

def make_launcher(root, executable, model, mtp, context):
    # All paths are shell-quoted. No system environment or service configuration is modified.
    instructions = [
        "#!/usr/bin/env bash", "set -euo pipefail",
        "export GUFO_BF16_PROFILE=0 GUFO_BF16_GDP_MEGA=0 GUFO_BF16_DENSITY=0 GUFO_BF16_SPARSE_DOWN=0",
        "export GUFO_BF16_PACKED_HEAD=1 GUFO_BF16_PACKED_PROJECTIONS=1",
        'if ! awk \'/MemAvailable:/ {exit !($2 >= 80*1024*1024)}\' /proc/meminfo; then',
        '  echo "At least 80 GiB available RAM is required by this conservative launcher." >&2; exit 1',
        "fi",
        'case "${CONTEXT:-'+str(context)+'}" in 32768|65536|131072|196608) ;; *) echo "Unsupported context setting." >&2; exit 1 ;; esac',
    ]
    argv = [str(executable), "serve", "llm", "--model", str(model)]
    require(mtp is not None, "The tested Q8_0 MTP sidecar is required.")
    argv += ["--mtp-model", str(mtp)]
    command = "exec " + shlex.join(argv) + ' --context "${CONTEXT:-'+str(context)+'}" --sessions 1 --host 127.0.0.1 --port "${PORT:-8081}" --served-model-name nemochonk-bf16 --reasoning-budget 8192 --log-progress'
    atomic_text(root/"start.sh", "\n".join(instructions+[command,""]), 0o700)
    # Optional desktop launcher is placed inside the owned directory, never into another application's folder.
    # Desktop Exec quoting differs from shell quoting. Use a fixed interpreter and reject ambiguous paths.
    p = str(root/"start.sh")
    escaped = p.replace("\\","\\\\").replace('"','\\"').replace("`","\\`").replace("$","\\$").replace("%","%%")
    entry = "[Desktop Entry]\nType=Application\nName=Gufo NemoChonk BF16\nExec=/bin/bash \""+escaped+"\"\nTerminal=true\nCategories=Development;\n"
    # Freedesktop Desktop Entry string escaping requires doubled backslashes in serialized values.
    atomic_text(root/"Start Gufo.desktop", entry.replace("\\","\\\\"), 0o700)

def install(config, log=print):
    mem = platform_check(log)
    require(config.context in (32768,65536,131072,196608), "Select a validated context setting.")
    require(1 <= config.jobs <= 4, "Build jobs must be between 1 and 4.")
    require(mem["MemAvailable"] >= 80*GIB, "At least 80 GiB available RAM required for installation and inference test. Close heavy workloads and retry.")
    require(config.mode in ("recommended","existing"), "Only the verified reference model is supported.")
    if config.mode == "existing":
        existing_files(config.model,config.mtp,log,False)
    require(config.accept_license,
            "Review and explicitly accept responsibility for complying with the model license before installation.")
    root = prepare_root(config.install_dir)
    fd = os.open(root/".install.lock", os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd,"w") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise InstallError("Another installer is active.") from e
        ensure_space(root, 12*GIB)
        if config.mode == "recommended":
            log("Reference model download is about 61.6 GB; allow additional space for source, build and download staging.")
        dependencies(log, config.allow_apt)
        # Download only after the source build and GPU tests pass.
        executable = build(root, log, config.jobs)
        model, mtp = model_download(root, config, log)
        smoke_test(root, executable, model, mtp, config.context, log)
        make_launcher(root, executable, model, mtp, config.context)
        atomic_text(root/"installation.json",json.dumps({"base":BASE,"patch_sha256":PATCH_SHA,
                    "executable":str(executable),"model":str(model),"mtp":str(mtp) if mtp else None,
                    "context":config.context},indent=2)+"\n")
        log("Installation complete. Launch start.sh or Start Gufo.desktop in the install directory.")
        log("Build, GPU tests and real inference smoke test passed. No server remains running.")
    return root

def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gui", action="store_true")
    p.add_argument("--cli", action="store_true",help="Run without a graphical interface.")
    p.add_argument("--check",action="store_true", help="Read-only platform, memory and GPU check.")
    p.add_argument("--install-dir", default=str(DEFAULT_ROOT))
    p.add_argument("--mode",choices=("recommended","existing"),default="recommended")
    p.add_argument("--model",help="Path to the exact reference first GGUF shard.")
    p.add_argument("--mtp",help="Path to the required reference Q8_0 MTP sidecar.")
    p.add_argument("--context",type=int,default=32768)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--allow-apt",action="store_true",help="Permit installing missing system packages through sudo apt.")
    p.add_argument("--accept-license",action="store_true",help="Confirm you reviewed the reference model's license and terms.")
    return p

def gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    window=tk.Tk()
    window.title("Gufo NemoChonk BF16 Installer")
    window.geometry("820x690")
    window.minsize(700,600)
    body=ttk.Frame(window,padding=22)
    body.pack(fill="both",expand=True)
    ttk.Label(body,text="Gufo NemoChonk BF16",font=("TkDefaultFont",18,"bold")).pack(anchor="w")
    ttk.Label(body,text="Ubuntu 26.04 • AMD gfx1151 • 128 GB unified-memory class").pack(anchor="w",pady=(0,14))
    reference=ttk.LabelFrame(body,text="Validated reference model",padding=12)
    reference.pack(fill="x",pady=(0,10))
    ttk.Label(reference,text="NemoChonk Nano 95B-A7B Preview",font=("TkDefaultFont",11,"bold")).pack(anchor="w")
    ttk.Label(reference,text="UD-Q8_K_XL + Q8_0 MTP • 61.56 GB download • SHA-256 verification").pack(anchor="w",pady=(4,0))
    mode=tk.StringVar(value="recommended")
    paths=ttk.Frame(body);paths.pack(fill="x")
    paths.columnconfigure(1,weight=1)
    install_dir=tk.StringVar(value=str(DEFAULT_ROOT))
    model=tk.StringVar(value="")
    mtp=tk.StringVar(value="")
    context=tk.StringVar(value="32768")
    jobs=tk.StringVar(value="2")
    def select_file(variable, directory=False):
        result=filedialog.askdirectory() if directory else filedialog.askopenfilename(filetypes=[("GGUF files","*.gguf")])
        if result:
            if directory:
                candidate=Path(result)
                if not (candidate/".installer-owned").is_file():
                    candidate=candidate/"gufo-nemochonk-bf16"
                result=str(candidate)
            variable.set(result)
    ttk.Label(paths,text="Install folder").grid(row=0,column=0,sticky="w",pady=2)
    ttk.Entry(paths,textvariable=install_dir).grid(row=0,column=1,sticky="ew",padx=8)
    ttk.Button(paths,text="Browse",command=lambda:select_file(install_dir,True)).grid(row=0,column=2)
    choices=ttk.LabelFrame(body,text="Model files",padding=10);choices.pack(fill="x",pady=10)
    existing=ttk.Frame(choices);existing.columnconfigure(1,weight=1)
    for row,(label,variable) in enumerate((("First reference GGUF shard",model),("Required Q8_0 MTP file",mtp))):
        ttk.Label(existing,text=label).grid(row=row,column=0,sticky="w",pady=2)
        ttk.Entry(existing,textvariable=variable).grid(row=row,column=1,sticky="ew",padx=8)
        ttk.Button(existing,text="Browse",command=lambda v=variable:select_file(v)).grid(row=row,column=2)
    def toggle_mode():
        if mode.get()=="existing":
            existing.pack(fill="x",pady=(6,0))
        else:
            existing.pack_forget()
    ttk.Radiobutton(choices,text="Download verified model (recommended)",variable=mode,value="recommended",command=toggle_mode).pack(anchor="w")
    ttk.Radiobutton(choices,text="Use identical model files already on disk",variable=mode,value="existing",command=toggle_mode).pack(anchor="w")
    allow=tk.BooleanVar(value=True)
    license_ok=tk.BooleanVar(value=False)
    ttk.Checkbutton(body,text="Allow installation of missing system packages (sudo prompt in terminal)",variable=allow).pack(anchor="w",pady=2)
    ttk.Checkbutton(body,text="I reviewed the reference model license and agree to comply with it",variable=license_ok).pack(anchor="w",pady=2)
    ttk.Label(body,text="License: huggingface.co/"+MANIFEST["repo"],wraplength=760).pack(anchor="w",pady=4)
    advanced=ttk.Frame(body)
    advanced.columnconfigure(1,weight=1)
    ttk.Label(advanced,text="Context tokens").grid(row=0,column=0,sticky="w")
    ttk.Combobox(advanced,textvariable=context,values=("32768","65536","131072","196608"),state="readonly").grid(row=0,column=1,sticky="ew",padx=8)
    ttk.Label(advanced,text="Build jobs").grid(row=1,column=0,sticky="w")
    ttk.Combobox(advanced,textvariable=jobs,values=("1","2","3","4"),state="readonly").grid(row=1,column=1,sticky="ew",padx=8)
    advance_button=ttk.Button(body,text="Advanced settings")
    advance_button.pack(anchor="w",pady=(4,0))
    def toggle_advanced():
        if advanced.winfo_ismapped():
            advanced.pack_forget();advance_button.configure(text="Advanced settings")
        else:
            advanced.pack(fill="x",after=advance_button,pady=4);advance_button.configure(text="Hide advanced settings")
    advance_button.configure(command=toggle_advanced)
    output_frame=ttk.LabelFrame(body,text="Installation progress",padding=6)
    output_frame.pack(fill="both",expand=True,pady=10)
    output=tk.Text(output_frame,height=6,wrap="word",state="disabled")
    scroll=ttk.Scrollbar(output_frame,command=output.yview)
    output.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",fill="y");output.pack(side="left",fill="both",expand=True)
    messages=queue.Queue()
    busy=False
    button=ttk.Button(body,text="Install")
    button.pack(anchor="e")
    def start():
        nonlocal busy
        if not license_ok.get():
            messagebox.showerror("License","Review and accept the reference model license first.");return
        if mode.get()=="existing" and not (model.get() and mtp.get()):
            messagebox.showerror("Model files","Select the first reference GGUF shard and the required Q8_0 MTP file.");return
        config=argparse.Namespace(mode=mode.get(),install_dir=install_dir.get(),model=model.get(),mtp=mtp.get(),
                                  context=int(context.get()),jobs=int(jobs.get()),allow_apt=allow.get(),
                                  accept_license=license_ok.get())
        if not messagebox.askyesno("Confirm installation","Build Gufo from pinned public source and verify the exact reference model? APT changes only if selected."):
            return
        busy=True;button.configure(state="disabled")
        def worker():
            try:
                install(config,messages.put)
                messages.put(("done","Installation complete. Start the generated launcher when ready."))
            except Exception as exc:
                messages.put(("error",str(exc)))
        threading.Thread(target=worker,daemon=True).start()
    button.configure(command=start)
    def poll():
        nonlocal busy
        try:
            while True:
                message=messages.get_nowait()
                if isinstance(message,tuple):
                    busy=False;button.configure(state="normal")
                    (messagebox.showinfo if message[0]=="done" else messagebox.showerror)("Installer",message[1])
                else:
                    output.configure(state="normal");output.insert("end",message+"\n");output.see("end");output.configure(state="disabled")
        except queue.Empty:
            pass
        window.after(100,poll)
    def close():
        if busy:
            messagebox.showinfo("Installation running","Wait for installation to complete or interrupt the terminal. Partial files are retained.")
        else:
            window.destroy()
    window.protocol("WM_DELETE_WINDOW",close)
    window.after(100,poll);window.mainloop()

def main():
    cfg=parser().parse_args()
    try:
        if cfg.check:
            platform_check(print)
            require(shutil.which("rocminfo"),"rocminfo not installed; install supported ROCm toolchain first.")
            require(re.search(r"^\s*Name:\s+gfx1151\s*$",capture(["rocminfo"]),re.M),"gfx1151 not detected.")
            print("Read-only check passed.")
        elif cfg.gui:
            gui()
        else:
            install(cfg)
    except (InstallError,OSError,ValueError,subprocess.SubprocessError) as exc:
        print("ERROR:",exc,file=sys.stderr);return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
