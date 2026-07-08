# torch, kernels & training stacks

Making torch, CUDA and training frameworks actually run on sm_120 (consumer Blackwell, RTX 50-series): which pins are dead on arrival, which walls are real, and the stacks measured to work.

### torch pins below 2.7 ship no sm_120 kernels: kill a doomed stack in 5 minutes

**Symptom:** `CUDA error: no kernel image is available for execution on the device` on the
first tensor op, while `torch.cuda.is_available()` returns `True` and the device enumerates fine.

**Cause:** torch wheels from the cu124/cu126 era (torch ≤ 2.6) contain no sm_120 kernels.
The GPU is visible; every kernel launch fails. If a repo pins torch ≤ 2.6, everything above
the pin (vLLM, flashinfer, custom ops) is dead on RTX 50-series. No environment work above
the pin can fix it.

**Fix:** before building any repo's full stack, test only its torch pin:

    uv venv /tmp/probe && source /tmp/probe/bin/activate
    uv pip install "torch==<their-pin>" --index-url https://download.pytorch.org/whl/cu124
    python -c 'import torch; x = torch.ones(2, device="cuda"); print(x + x)'

If that fails with "no kernel image", stop: reimplement the recipe on torch ≥ 2.7 + cu128
instead of building their stack. Old-transformers-on-new-torch is salvageable;
old-torch never is.

**Verified:** 2026-07-02 · RTX 5090 32GB · torch 2.6.0+cu124 fails, 2.10+cu128 works

### custom trust_remote_code models inherit transformers version skew: pin the OLD transformers, keep the NEW torch

**Symptom:** a `trust_remote_code` checkpoint fails to load on current transformers with a
cascade of import and config errors: a removed class (for DeepSeek-OCR-2, `LlamaFlashAttention2`,
needed just to define a subclass even though `eager` attention was selected), a removed utility
(`is_torch_fx_available`), then missing config fields (`attention_bias`, `attention_dropout`).

**Cause:** custom modeling code that does `from transformers.models.llama.modeling_llama import
LlamaAttention` reuses the installed library's own classes instead of vendoring a fixed copy, so
it inherits every API change since the version the model was tested on. Config-field errors are
the tell that a shallow shim will not be enough: the imported class's config surface has grown
past what the checkpoint's schema provides, which is not a one-off renamed symbol.

**Fix:** create a dedicated venv pinning the model's originally-tested transformers version
exactly (DeepSeek-OCR-2: `transformers==4.46.3`), paired with a modern sm_120-capable torch
(2.11+cu128). Old transformers, new torch, never the reverse: transformers itself needs no
Blackwell-specific code (that is torch/CUDA's job), so the pairing is safe and resolves the
whole cascade at once, cheaper than shimming each break as it surfaces. A model that looks
unrunnable under shimming may simply be version-skewed: version-match first, shim last.

**Verified:** 2026-07-01 · RTX 5090 32GB · transformers 4.46.3 + torch 2.11+cu128

### torch.compile is a real ~4x speed lever on sm_120, but it does not flip a model-size gap

**Claim:** `torch.compile` delivered 4.1x throughput on a 4B TTS model on one RTX 5090, with
quality unchanged, yet a 4x-smaller uncompiled model still won every speed axis.

**Why it matters:** vendor "fast with compile" claims are usually datacenter numbers (here an
H200 RTF < 0.5). Measured on consumer Blackwell: Fish-S2-Pro with `--compile` went from
RTFx 0.39 to 1.59 (4.1x) and first-audio 9.74 s to 2.11 s (4.6x), WER and speaker-similarity
unchanged, so it is a pure speed lever. But the uncompiled Qwen3-TTS-1.7B still ran 2.22x RTFx
with 1.72 s first-audio: the gap shrank from 5.7x to 1.4x and did not close. Budget for a
~110 s compile warm-up at startup.

**How to apply:** treat compile as a deployment lever, not a ranking-changer. Report the
out-of-box number and the compiled number separately. Launch used here:

    tools/api_server.py --listen 0.0.0.0:8087 \
      --llama-checkpoint-path ~/models/fish-s2-pro \
      --decoder-checkpoint-path ~/models/fish-s2-pro/codec.pth \
      --decoder-config-name modded_dac_vq --compile

Full numbers: https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks

**Verified:** 2026-06-22 · RTX 5090 32GB · torch 2.8 · Fish-S2-Pro vs Qwen3-TTS-1.7B

### single-GPU multi-turn RL (GRPO) runs on sm_120: the flash-attn fork has Blackwell kernels, Docker Compose v2 is the only real wall

**Claim:** SkyRL (at commit `43aab09`) runs colocated single-GPU GRPO end-to-end on one
RTX 5090, including Docker-based rollouts, reward computation and FSDP optimizer steps.

**Why it matters:** the predicted blocker was flash-attn, and it is a false alarm: the pinned
flash-attn 2.8.3 fork wheel (lesj0610, `cu12torch2.10-cp312`) contains sm_120 kernels and runs.
vLLM 0.19 initialises on sm_120, and FSDP2 with `world_size=1` colocates with vLLM (vLLM sleeps
during the optimizer step). The one genuine wall was Docker Compose v2 missing from the box's
Docker install.

**How to apply:**

    # install at the pinned commit
    uv sync --extra fsdp
    # run with the synced interpreter, bypassing the script's isolated-env wrapper
    .venv/bin/python <run-script>
    # Docker Compose v2 without sudo: user plugin path
    mkdir -p ~/.docker/cli-plugins && cp docker-compose ~/.docker/cli-plugins/

Caveat before committing GPU-days: a meaningful on-policy result needs a model that actually
earns reward on your tasks. Qwen3-1.7B did (pass@8 0.75 on simple terminal tasks); Qwen3-0.6B
earned zero reward and can learn nothing from GRPO advantages.

**Verified:** 2026-06-16 · RTX 5090 32GB · torch 2.10+cu128 · vLLM 0.19 · flash-attn 2.8.3 fork

### FP8 RL is walled twice on a toolkit-less Blackwell box; GRPO with use_vllm=False is the escape hatch

**Symptom:** Unsloth FP8 RL (`load_in_fp8=True`) fails with `SM 12.x requires CUDA >= 12.9`;
downgrade attempts then crash at LoRA warmup with `'LRUCacheWorkerLoRAManager' has no attribute
get_dummy_lora_warmup_rank` or `NameError: align_completion_tool_mask`.

**Cause:** two stacked problems. First, FP8 rollouts route through vLLM with `quantization=fp8`,
whose flashinfer FP8 GEMM kernels need CUDA ≥ 12.9 from a system toolkit (the box had 12.8).
Second, a version knot: FP8 RL needs vLLM `fast_inference` + `enable_lora`, but the only
Blackwell-wheel vLLM at the time (0.21, torch 2.11+cu130) forces an older unsloth (2026.3.11)
with a broken LoRA warmup and a broken GRPO loss, while the proven unsloth (2026.6.1) needs
torch 2.10. The two cannot share one env.

**Fix:** run GRPO with `use_vllm=False`: rollouts go through plain HF generation, which is
vLLM-free and sidesteps the toolkit and the version knot entirely. Slower rollouts, but it
loads and runs as-is. Measured result with that path: Qwen3-4B QLoRA GRPO (reward = correctness
plus answer-format, 150 steps, num_generations=8) lifted GSM8K 60.67% to 68.33% (+7.66 pts,
n=300, greedy, identical harness both sides). Keep the GRPO env dedicated: TRL's GRPO trainer
hard-imports `mergekit`, which forces package downgrades in a shared env.

**Verified:** 2026-06-06 · RTX 5090 32GB · unsloth 2026.6.1 · CUDA 12.8 toolkit

### the working Blackwell training stack: Triton bundles its own ptxas, bitsandbytes 4-bit works, vLLM quant is the only piece that needs a system toolkit

**Claim:** on a box with no (or an old) system CUDA toolkit, llama.cpp covers quantized
inference and a Triton-based stack covers training; only vLLM quantized inference is blocked.

**Why it matters:** vLLM 0.21 crashes loading any quant without a system nvcc, because its
cutlass FP4/FP8 GEMM kernels JIT-compile via flashinfer: NVFP4 fails with `No supported CUDA
architectures for [12]`, FP8 with `SM 12.x requires CUDA >= 12.9`. Unquantized vLLM works.
Training never hits this wall: Triton bundles its own ptxas and JIT-compiles on sm_120.

**How to apply:** the measured QLoRA stack. System Pythons that are too new have no ML wheels
(3.14 here), so build a standalone env:

    uv venv --python 3.12
    uv pip install torch --index-url https://download.pytorch.org/whl/cu128
    uv pip install unsloth peft trl bitsandbytes

bitsandbytes 4-bit works on Blackwell. Before trusting the stack, verify
`torch.cuda.get_device_capability() == (12, 0)` and complete one bnb 4-bit model load.
A 1-4B QLoRA fits in ~13 GB of headroom, so it can train alongside a resident ~21 GB
inference server on a 32 GB card.

**Verified:** 2026-06-05 · RTX 5090 32GB · vLLM 0.21 · unsloth 2026.6.1 · torch cu128

### RTX 50-series first hour: Secure Boot off, the -open driver variant, CUDA from NVIDIA's own repo

**Symptom:** the Ubuntu Server installer hangs 10+ minutes probing storage or reaching
mirrors; after install, `nvidia-smi` reports "no devices found" with the driver apparently
installed.

**Cause:** three separate first-hour traps. Secure Boot blocks the installer's NVMe probing
and mirror access. Blackwell GPUs require the open kernel modules: the closed driver
(nvidia-driver-595) installs cleanly but cannot see the device; only the -open variant
(nvidia-driver-595-open) works. And the distro-packaged CUDA (12.4 via apt) is too old for
Blackwell's compute_120a.

**Fix:** disable Secure Boot in BIOS before installing. Install `nvidia-driver-<ver>-open`,
never the closed variant. Add NVIDIA's own repository and install its cuda-toolkit (13.3 at
the time of setup) instead of the apt-packaged one.

**Verified:** 2026-05 (initial machine setup) · RTX 5090 32GB · Ubuntu Server 26.04 · nvidia-driver-595-open
