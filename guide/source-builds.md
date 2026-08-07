# building from source on sm_120

Compiler walls, environment archaeology and packaging traps that surface when research repos meet consumer Blackwell.

### nvcc 13.3 refuses gcc 15: CUDA configure hard-fails on stock Ubuntu 26.04

**Symptom:** a CMake CUDA project (hit on whisper.cpp) dies at configure time inside `CMakeDetermineCUDACompiler.cmake`: `error: #error -- unsupported GNU version! gcc versions later than 14 are not supported! The nvcc flag '-allow-unsupported-compiler' can be used to override this version check...` then `Configuring incomplete, errors occurred!` and a dangling `gmake: *** No rule to make target 'Makefile'`.

**Cause:** Ubuntu 26.04 ships gcc 15.2.0 as the default host compiler; CUDA 13.3's host_config.h caps supported GNU at 14. The compiler-id probe fails before any project code compiles.

**Fix:** install `g++-14` alongside and pin it as the CUDA host compiler; a from-source llama.cpp CUDA build on the same box completes 100% with `-- CUDA host compiler is GNU 14.3.0`. Alternatives, in descending order of sanity: build the project against a coexisting cuda-12.8 toolkit (parakeet.cpp built clean that way on the same day, same box), or `-allow-unsupported-compiler` if you enjoy debugging miscompiles. Related notes from the same builds: ggml silently rewrites `120` to `120a` in `CMAKE_CUDA_ARCHITECTURES` (do not hand-pin 120 and expect it to stick), and two CUDA toolkits coexisting (12.8 + 13.3) is a perfectly workable state as long as every lane pins its own `CUDA_HOME` and nothing trusts the `/usr/local/cuda` symlink.

**Verified:** 2026-06-10 · RTX 5090 32GB · Ubuntu 26.04, nvcc 13.3.33 vs gcc 15.2.0, g++-14 14.3.0, cmake 4.2.3

### a CUDA build can pass every health check while running on CPU: assert the VRAM footprint after serve

**Symptom:** a docker-staged llama.cpp fork (custom CUDA kernels, `CUDA_ARCHITECTURES='89-real;120-real'`) builds clean, the copied binaries serve, generation works, benchmarks run. The only tell: VRAM usage is ~2MiB where the model should hold 9 to 11GB.

**Cause:** the image's staging step bundled cublas/cudart/ggml but not NCCL. `libggml-cuda.so` links `libnccl.so.2`; when the loader can't resolve it, llama.cpp silently degrades to CPU instead of failing. `ldd libggml-cuda.so` shows `libnccl.so.2 => not found`. Two extra traps while fixing it: plain `docker cp` of `libnccl.so.2` copies the symlink (dangling on the host) rather than the file, so you need `docker cp -L`; and `docker run` of an nvidia/cuda base image prepends an entrypoint banner that pollutes command substitution, so extract files with `docker create` + `docker cp` instead.

**Fix:** `cid=$(docker create nvidia/cuda:13.0.2-devel-ubuntu24.04); docker cp -L "$cid:/usr/lib/x86_64-linux-gnu/libnccl.so.2" <bindir>/`, re-run `ldd` until everything resolves, and adopt the rule permanently: after any serve, assert the expected VRAM footprint (`nvidia-smi --query-gpu=memory.used`) before trusting a single number the server produces. On the third attempt the server came up genuinely GPU-resident (`CUDA0: NVIDIA GeForce RTX 5090`, ARCHS 890,1200).

**Verified:** 2026-08-04 · RTX 5090 32GB · llama.cpp fork built in docker (CUDA 13.0.2 image), served on host

### sglang from source now needs rustc AND protoc: the python package build compiles a gRPC crate

**Symptom:** `uv pip install -e python` on an sglang checkout fails with `error: can't find Rust compiler`. Install Rust and it fails again, deeper: `cargo rustc --manifest-path ../rust/sglang-grpc/Cargo.toml` dies with ``Could not find `protoc` ``.

**Cause:** sglang's python package now declares a setuptools-rust extension module (`[[tool.setuptools-rust.ext-modules]]` in `python/pyproject.toml`, target `sglang.srt.grpc._core`, built from `rust/sglang-grpc`). It is unconditional: there is no env flag to skip it, so every source install compiles the crate, and prost-build inside it shells out to the protobuf compiler. Wheel installs from PyPI never hit this; any from-source or editable install does.

**Fix:** both tools install user-local, no sudo:

    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    # protoc: grab the linux-x86_64 zip from protobuf releases, unzip to ~/.local/protoc
    export PROTOC="$HOME/.local/protoc/bin/protoc"
    PATH="$HOME/.cargo/bin:$HOME/.local/protoc/bin:$PATH" uv pip install -e python

**Verified:** 2026-07-10 · RTX 5090 32GB · sglang main (0.0.0.dev51), rustc 1.97.0, protoc 35.1, uv 0.11.19, Python 3.12

### PyPI latex2sympy2 is broken on modern Python: install the Qwen2.5-Eval vendored 1.9.0 instead

**Symptom:** `from .gen.PSParser import PSParser` raises `attempted relative import with no known parent package`, or antlr fails with `Could not deserialize ATN (expected 4)`, on Python 3.12/3.13. With uv, the resolve hard-fails outright.

**Cause** (corrected 2026-07-08 after re-verification): the PyPI `latex2sympy2` wheels (1.9.0 and 1.9.1) are internally consistent — their `gen/` parser tables are generated by antlr 4.7.2, matching the pinned `antlr4-python3-runtime==4.7.2`. The breakage has two layers. On Python 3.13 the pinned antlr 4.7.2 cannot import at all (`from typing.io import TextIO` was removed from the stdlib), so the package is unconditionally dead there. On Python 3.12 it works standalone as pinned, but any modern maths-eval stack needs antlr 4.11.x, so uv hard-fails the resolve; the `--no-deps` + antlr 4.11.1 workaround then fails with `Could not deserialize ATN with version  (expected 4)` because the 4.7.2 serialisation format is unreadable by the 4.11 deserialiser (not because the tables "need" 4.11.1). The Qwen2.5-Eval vendored copy works because its parser was regenerated against antlr 4.11.1. This package is the de-facto dependency of the Qwen2.5-Math grader (`extract_answer` + `math_equal`), so any maths eval reproduction hits it. Upstream is dormant (last release 2023, issues disabled); the complete fix has been sitting in an open PR since 2024, and the actively maintained successor is `latex2sympy2_extended`.

**Fix:** install the copy vendored inside the Qwen2.5-Eval repo (reachable via zitian-gao/one-shot-em at `Qwen2.5-Eval/evaluation/latex2sympy/`), which pairs 1.9.0 with a matching generated parser:

    pip install ./Qwen2.5-Eval/evaluation/latex2sympy
    pip install "antlr4-python3-runtime==4.11.1" "sympy==1.12" regex

Keep this in a dedicated CPU grader venv, separate from your vLLM env (the pins clash). Then `from latex2sympy2 import latex2sympy` resolves and `\frac{1}{2}==0.5` grades True. Vendor the repo's `grader.py` `math_equal` verbatim rather than reimplementing math grading. The working install is pure Python: you can `cp -r` its `latex2sympy2.py`, `gen/` and dist-info from one python3.12 venv's site-packages into another and the grader imports clean, which is the fastest way to add grading to a training env.

**Verified:** 2026-06-24 and 2026-07-02 · RTX 5090 32GB · Python 3.12/3.13, latex2sympy2 1.9.0 (vendored), antlr4-python3-runtime 4.11.1, sympy 1.12

### torch from an --index-url replaces PyPI, torchaudio must match torch's CUDA ABI, and 2023-era audio stacks need three shims

**Symptom:** `uv pip install <package> torch --index-url https://download.pytorch.org/whl/cu128` fails silently and leaves an empty env. A PyPI torchaudio against a cu128 torch raises `Detected ... different CUDA versions` at import. Speaker-similarity (SIM-o) code that loads WavLM via `torch.hub.load("s3prl/s3prl", ...)` dies with `EOFError` in any non-interactive run, or breaks on torchaudio 2.x with missing `set_audio_backend` / `torchaudio.sox_effects`.

**Cause:** `--index-url` REPLACES PyPI rather than adding to it, so any package not hosted on the pytorch index is unresolvable in that command. uv treats `torchaudio==X` as satisfied regardless of the `+cuXXX` local tag, so a wrong-ABI build stays put. s3prl's torch.hub entry point blocks on an interactive trust prompt, and its default hubconf eagerly imports the whole upstream model zoo, parts of which no longer import on torchaudio 2.x.

**Fix:** install torch from the CUDA index first, then the package from PyPI in a separate command. Force the matching torchaudio:

    uv pip install --reinstall-package torchaudio torchaudio --index-url https://download.pytorch.org/whl/cu128

For the s3prl/WavLM path: pre-clone s3prl to `~/.cache/torch/hub/s3prl_s3prl_main` so the `source="local"` branch is taken and no prompt fires; overwrite its hubconf with a wavlm-only import (`from s3prl.upstream.wavlm.hubconf import wavlm_large`) so the broken upstreams are never touched; add no-op `set_audio_backend`/`get_audio_backend`/`list_audio_backend` shims. Related traps from the same build: `pyaudio` needs PortAudio headers (absent on a headless server) and is only used for mic playback, so drop it from an editable clone's deps; fish-speech's `api_server` speaks ormsgpack (`content-type: application/msgpack`), not JSON, with reference audio as raw bytes; batch any Whisper round-trip check load-once, because per-clip CLI calls reload the ~3GB model every time and the repeated allocation contends with a co-resident server until CUDA calls fail intermittently. And `pgrep -f`/`pkill -f` self-match the shell running them over SSH (exit 255 kills your session): kill by PID.

**Verified:** 2026-06-18 · RTX 5090 32GB · torch 2.8.0+cu128 (4B TTS) and torch 2.11 (metric env), torchaudio 2.x

### llama.cpp from master fails to build headless: disable the embedded web UI, and -no-cnv is gone

**Symptom:** a fresh llama.cpp build fails on a headless box because `llama-server` depends on the `llama-ui-assets` target, which tries npm (not installed) and then an interactive HuggingFace download (blocked non-interactive). Separately, a `-no-cnv` smoke test hangs at `>`: llama-cli prints `--no-conversation is not supported ... use llama-completion instead` and always enters a chat REPL.

**Cause:** from around build b9653, llama.cpp embeds a web UI and the server target hard-depends on its assets. A stale `tools/ui/dist/index.html` forces the validation path, which then demands a full PWA asset set (`bundle[hash].js`, `sw.js`, `manifest.webmanifest`) and fails. `-no-cnv` was removed from llama-cli in the same era.

**Fix:**

    rm -rf tools/ui/dist build/tools/ui/dist
    cmake -B build -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FA=ON -DCMAKE_BUILD_TYPE=Release

With no asset dir present, the embed step (`scripts/ui-assets.cmake`) hits its empty-UI fallback and emits a valid empty ui.cpp/ui.h. For non-interactive smoke tests use `llama-completion -m <model> -ngl 0 -p "<prompt>" -n <N>`.

**Verified:** 2026-06-15 · RTX 5090 32GB · llama.cpp ~b9653

### cmake over non-interactive SSH cannot find nvcc, and llama-cli is silent in detached tmux

**Symptom:** a CUDA cmake configure over `ssh host "cmake ..."` dies with `No CMAKE_CUDA_COMPILER could be found` even though nvcc is installed and works in an interactive shell. Separately, `llama-cli -st` produces no output at all when run inside a detached tmux session.

**Cause:** nvcc lives under `/usr/local/cuda-*/bin`, which is not on the PATH of a bare non-interactive SSH shell. llama-cli's single-turn interactive mode needs a controlling terminal; detached tmux has none, so it returns empty content.

**Fix:** pass the compiler explicitly and put the toolkit on PATH for the configure:

    export PATH=/usr/local/cuda-12.8/bin:$PATH
    cmake -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA=ON

Expect the first example target to compile the entire CUDA backend (the long pole); every later target links the built libs in seconds. Build in an isolated clone so a production server binary is never at risk. For scripted generation, do not parse the interactive CLI: run llama-server and hit `/v1/chat/completions`, which returns clean JSON with `timings.predicted_per_second` and an exact `predicted_n`, loading the model once. Reasoning toggles for such servers must go on the launch command (`--reasoning off`, or `--chat-template-kwargs '{"enable_thinking": false}'`); the per-request kwarg is ignored.

**Verified:** 2026-06-11 · RTX 5090 32GB · CUDA 12.8, g++-14

### CUDA 13.x miscompiles SOFT_MAX for sm_120, and CUDA 12.8 needs a glibc 2.41 header patch

**Symptom:** a llama.cpp build under CUDA 13.x compiles cleanly, then crashes at runtime with a CUDA error in SOFT_MAX. Rebuilding under CUDA 12.8 on a current Ubuntu fails at compile time instead, with declaration conflicts on `cospi`, `sinpi` and `rsqrt` between glibc's math.h and CUDA's `math_functions.h`, and nvcc rejects the system GCC 15 as unsupported.

**Cause:** CUDA 13.x nvcc has a codegen bug for sm_120/sm_120a SOFT_MAX kernels; CUDA 12.8 generates correct code. glibc 2.41 declares `cospi`, `sinpi`, `rsqrt` (and float variants) with `noexcept(true)`, which clashes with CUDA 12.8's older declarations. CUDA 12.8 also predates GCC 15 support.

**Fix:** build with CUDA 12.8 + GCC 14, and patch the six conflicting declarations in `/usr/local/cuda-12.8/targets/x86_64-linux/include/crt/math_functions.h` (lines 597, 621, 2556, 2579, 2601, 2623) to add `noexcept(true)`; keep a `.bak` and reapply the patch after any toolkit reinstall. Working cmake configuration:

    cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_CUDA_FORCE_CUBLAS=OFF \
      -DCUDAToolkit_ROOT=/usr/local/cuda-12.8 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
      -DCMAKE_CUDA_HOST_COMPILER=g++-14 -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14

Reference throughput for a healthy build: pp512 9,302 t/s, tg128 273 t/s (Qwen3.6-35B-A3B Q4_K_M, 20.6 GiB, fully GPU-offloaded). Unrelated but from the same setup pass: the HuggingFace CLI renamed from `huggingface-cli` to `hf` (`hf auth login`); install `hf_xet` for fast parallel downloads.

**Verified:** 2026-05/06 (setup era) · RTX 5090 32GB · CUDA 12.8 and 13.x, glibc 2.41, GCC 14

### never .resolve() a path from the HuggingFace cache

**Symptom:** a model path like `Model-Name.gguf` turns into a bare hash blob such as `ac0e2c11...` somewhere in your tooling, and file-extension-based engine detection breaks.

**Cause:** the HF cache stores files as content-addressed blobs with symlinked filenames. `Path.resolve()` follows the symlink to the blob, discarding the meaningful filename and its extension.

**Fix:** use `.expanduser()` only; never `.resolve()` a path that may point into the HF cache. If a service needs a durable model path, point it at a stable symlink you control (for example `~/models/X.gguf` aimed at the snapshot), not at the blob.

**Verified:** 2026-05/06 (setup era) · RTX 5090 32GB
