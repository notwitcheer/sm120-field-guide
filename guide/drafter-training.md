# training draft heads on one card

Training an EAGLE-3 speculative-decoding draft head needs the teacher's internal activations, which normally means either terabytes of disk or a multi-GPU node. Neither exists on a consumer box. These entries are the measured path to training a draft head for a 36B teacher on a single RTX 5090 32GB: what breaks, why, and the exact memory arithmetic that makes it fit.

Stack used throughout: SpecForge (base `357a97e`) with the sglang target backend, sglang 0.5.14, torch 2.11+cu130, teacher served 4-bit (AWQ, compressed-tensors format).

### EAGLE-3 offline training stores the teacher's brain scan: ~41KB per token, terabytes per recipe

**Claim:** offline hidden-state extraction for a hidden-size-5120 teacher costs ~41KB of disk
per training token, which puts the community-proven 54K-sample recipe at ~4.5TB. Online mode
trades that disk for GPU-hours and is the only single-box path.

**Why it matters:** a draft head trains on activations, not text: 3 aux hidden layers plus the
final one, 4 × hidden_size values per token (5120 hidden → 4 × 5120 × 2 bytes bf16 ≈ 41KB, about
10,000× the text's own bytes). A single 2K-token conversation caches to ~84MB. Offline mode buys
one cheap training pass (the teacher never runs again) at a disk price consumer boxes cannot pay.
Online mode recomputes activations per batch: zero storage, teacher resident in VRAM, and the
cost moves to unattended GPU-hours.

**How to apply:** run the arithmetic before choosing a mode: `samples × avg_tokens × 4 ×
hidden_size × 2 bytes`. If it exceeds your free disk, plan for online mode and budget nights,
not days. Chunked offline (extract, train, delete, repeat) exists as a fallback but breaks
whole-set epoch shuffling.

**Verified:** 2026-07-08 · RTX 5090 32GB · SpecForge offline example vs measured online run

### transformers decompresses 4-bit compressed-tensors on the first forward: big teachers OOM after loading fine

**Symptom:** a compressed-tensors 4-bit checkpoint loads onto the GPU at its compressed size
(a 36B AWQ teacher: 21.2 GiB resident, load looks successful), then the first forward pass
OOMs inside `ct_decompress_hook` → `decompress_model` → `unpack_from_int32`.

**Cause:** the transformers + compressed-tensors path has no quantized-kernel runtime. Compressed
loading is storage-only: a forward pre-hook decompresses the entire model to bf16 on first use
(their source says it directly: "This allows for generation without requiring CT to handle
quantized kernels"). A 36B teacher inflates toward 72GB and dies on any consumer card.
`run_compressed=True` does not prevent the hook in this stack.

**Fix:** never run a large quantized teacher through transformers. Serve it in an engine with
real w4a16 kernels (sglang or vLLM load the same checkpoint compressed via marlin-class kernels
and it stays at ~19.5 GiB). For training frameworks with pluggable target backends
(SpecForge: `--target-model-backend sglang`), point the teacher at the engine backend and keep
the HF backend for small unquantized targets only.

**Verified:** 2026-07-08 · RTX 5090 32GB · transformers 4.57.1 + compressed-tensors vs sglang 0.5.14

### FSDP allocates gradient storage for frozen params: a vocab × hidden OOM in backward is the tell

**Symptom:** backward OOMs on an allocation whose size is exactly `vocab_size × hidden_size × 2`
bytes (155K vocab × 5120 hidden → the failing 1.48 GiB), even though the embedding it corresponds
to is frozen (`requires_grad=False`) and correctly excluded from the optimizer.

**Cause:** FSDP flattens frozen and trainable params into shared flat-parameter groups and
allocates gradient storage for the whole group. A frozen embedding inside an FSDP wrap still
gets a full-size gradient buffer on the first backward. The allocation is seq-length-independent,
which is how you distinguish it from an activation blow-up: shrink max_length and the failing
size does not move.

**Fix:** on a single GPU, skip the FSDP wrap entirely (it provides no sharding at world_size 1):

    if dist.get_world_size() > 1:
        model = FSDP(model, ...)

Guard any `FSDP.state_dict_type(...)` save paths with `isinstance(model, FSDP)`. This freed the
full phantom gradient and cost nothing.

**Verified:** 2026-07-09 · RTX 5090 32GB · torch 2.11 FSDP, SHARD_GRAD_OP, use_orig_params=True

### the co-residency budget: a 36B teacher plus a draft training loop in 31.4 GiB

**Claim:** a 4-bit 36B teacher and a 704M-param EAGLE-3 draft training loop fit together on one
32GB card at max-length 1024 (batch 1), after moving ~10 GiB of training state to host RAM and
eliminating 1.5 GiB of phantom FSDP gradient. Naive online mode wants ~41 GiB and cannot fit.

**Why it matters:** the measured budget, in GiB: teacher weights 19.5 + teacher KV/engine ~3.5 +
draft bf16 params ~1.4 (embedding moved to host) + draft grads 1.4 + TTT activations ~3.5 ≈ 29.3,
against 31.4 usable. The three moves that close the gap: (1) fp32 master params + AdamW moments
(8.4 GiB for a 704M draft) live in host RAM, with the optimizer step on CPU at ~0.5s per step;
(2) the frozen input embedding (1.6 GiB) also lives in host RAM, since it does one lookup per
batch (~20MB of vectors transferred); (3) the FSDP frozen-gradient fix above. First training
night under this budget: 7,000 steps in 6h50m, expected acceptance 0.05 → 0.27 and climbing.

**How to apply:** the offload targets are the state that is touched once per step, not per
layer: optimizer masters/moments and frozen embeddings. Keep bf16 params, grads and activations
on the GPU. At max-length 2048 this budget still misses by ~250MB (the TTT unroll retains
activations across steps); recipe-length 2048 needs gradient checkpointing over the unroll,
which does not compose safely with the mutable KV cache without upstream work. Train at 1024
or wait for that patch.

**Verified:** 2026-07-09 · RTX 5090 32GB · SpecForge online mode, sglang backend, 54K-sample set

### the serving engine's memory floor counts everything allocated before it: init order is worth 2.3 GiB

**Symptom:** the teacher engine refuses to start with "Loaded weights leave no GPU memory for
the KV cache under --mem-fraction-static=X. Raise above 0.78", forcing a fraction so high the
training side OOMs, no matter how the fraction is tuned.

**Cause:** the engine profiles free memory at its own init. Everything the training script
allocated before that moment (draft model, buffers) inflates the engine's minimum viable
fraction: with the draft built first, the floor measured 0.784 of 31.4 GiB; the KV pool then
starves at any fraction the trainer can survive.

**Fix:** build the draft model on CPU, initialise the engine first, then move the draft to the
GPU. The floor dropped from 0.784 to 0.710, which handed ~2.3 GiB back to the split and let the
engine run at 0.733 with a real KV pool. In SpecForge this is a two-line change: drop `.cuda()`
from the draft constructor and call it after `build_target_model(...)`.

**Verified:** 2026-07-09 · RTX 5090 32GB · sglang 0.5.14 in-process engine, floors read from its own error

### porting a llama-family arch to an engine: never derive head_dim, and reuse the maintained twin

**Claim:** a llama-family model that an engine does not support (here Seed-OSS in sglang) ports
in one model file if you copy the engine's closest maintained sibling and wire only the real
deltas. The trap is head_dim: Seed-OSS runs 80 heads × head_dim 128 = 2 × hidden_size, so any
code path that derives `head_dim = hidden // num_heads` builds wrong-shaped projections and the
weights refuse to load.

**Why it matters:** the ancient "add model X" PR sitting unmerged upstream (Seed-OSS: 7 months
stale) is usually written against a long-gone internal API. Porting from the engine's current
qwen2.py (llama + QKV bias, the same deltas Seed-OSS needs) took an evening and inherited the
maintained EAGLE-3 aux-hidden capture hooks for free. Read `head_dim`, `attention_bias` and
`rope_scaling` from the config explicitly; normalise `rope_scaling: {"rope_type": "default"}`
to none before the rope factory sees it.

**How to apply:** verify the port behaviourally before trusting it for training: greedy
arithmetic, a needle at 1K+ tokens (rope wiring), the model's own identity via its chat
template, and zero "not found in params_dict" lines in the weight-loading log. Coherent short
text alone does not clear a wrong rope base.

**Verified:** 2026-07-09 · RTX 5090 32GB · sglang 0.5.14, Seed-OSS 36B AWQ, probes all pass
