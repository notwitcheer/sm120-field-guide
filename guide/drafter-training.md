# training draft heads on one card

Training an EAGLE-3 speculative-decoding draft head needs the teacher's internal activations, which normally means either terabytes of disk or a multi-GPU node. Neither exists on a consumer box. These entries are the measured path to training a draft head for a 36B teacher on a single RTX 5090 32GB: what breaks, why, and the exact memory arithmetic that makes it fit.

Stack used throughout: SpecForge (base `357a97e`) with the sglang target backend, sglang 0.5.14, torch 2.11+cu130, teacher served 4-bit (AWQ, compressed-tensors format).

### accept-length saturates long before the epoch ends: put a cheap fixed-eval point on every night

**Symptom:** a 54K-step single-GPU online EAGLE-3 run (nightly 7000-step blocks) looked like it was still training, but the fixed-eval smoke curve was flat from step 14000: prose accept-len 1.38 at 14000, 21000, 28000, 42000, 49000 and 54000, identical to two decimals; code oscillating 1.55 to 1.68 with no trend. The full release bench agreed (step 21000 vs 54000: 1.40x/1.41x/1.53x/1.30x vs 1.38x/1.38x/1.57x/1.29x across prose/code/repetitive/chat). Five nights of GPU time, roughly 35 hours, bought nothing.

**Cause:** batch-size-1 online training over a fixed 54K-sample set converges the draft head within the first ~40% of one epoch; the remaining steps re-walk data the head already fits.

**Fix:** run one cheap fixed-config eval point after every night (same engine config, same prompts, greedy, only the checkpoint changes; ~minutes). Two flat successive points means the release bench will be flat too; stop, or keep going only for bookkeeping reasons you can name. Corollary for disk: head checkpoints at save-interval 2000 are ~7.3GB each; once the curve is flat, keep curve points only.

**Verified:** 2026-07-17 · RTX 5090 32GB · SpecForge t087 lane, 36B AWQ teacher, nightly smokes Jul 9-17

### a bigger draft tree can raise acceptance and still lose: select spec-decode configs by tok/s

**Symptom:** tree-5-8-16 beat tree-3-4-8 on accept-length on every workload (up to 2.22 vs 2.06 on repetitive text) and lost on tok/s everywhere (98.1 vs 103.5 tok/s on the same cell). The inversion held across two different teachers (36B and 27B AWQ), all checkpoints, all four workloads.

**Cause:** 5 steps × top-8 × 16 draft tokens raises the draft+verify cost per accepted token faster than acceptance grows; on one 32GB card there is no spare compute to hide the overhead.

**Fix:** accept-length is a diagnostic, not the objective. Select the serving config by measured tok/s on your workloads; use accept-len only to explain why a config won or lost, and keep the standing sanity gate that speedup must be ≤ accept-len on every cell.

**Verified:** 2026-08-07 · RTX 5090 32GB · sglang 0.5.14, EAGLE-3 heads for 36B AWQ (t087) and Gemma-3-27B-it AWQ

### multi-night training: pin the vocab-mapping file across every resume, and warm it with a shakedown

**Symptom:** SpecForge auto-generates the draft-vocab mapping and caches it under a hash keyed on run parameters including max-length. On `--resume`, any parameter drift regenerates a different mapping and the drafter silently trains against remapped vocab ids: the silent-remap trap already in this guide, with a resume-specific bite.

**Fix, three parts.** (1) pass `--vocab-mapping-path` pinned to night 1's generated file on every continuation night, and hard-abort the night if the file is missing. (2) before arming night 1 on a new teacher, run a 3-step shakedown with parameters IDENTICAL to the night script into a throwaway output dir: it proves the whole sm_120 path (teacher loads, steps run, no OOM) and, because the cache key hashes the run params, it leaves exactly the mapping file night 1 will look up. (3) know that `--max-num-steps` is an ABSOLUTE global-step cap under `--resume` (restored from `training_state.pt`): arming "14000" after a 7000-step night trains 7000 more steps, not 14000, and a cap at or below the current step exits after zero. Arm nights as latest+N, clamped to the epoch end.

For the record, the VRAM regime that fits a 27B AWQ teacher plus trainer in 32GB: sglang `mem-fraction-static 0.733`, `context-length 2048`, `--optimizer-cpu-offload`, `--draft-embedding-cpu`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, batch 1, max-length 1024.

**Verified:** 2026-08-05/07 · RTX 5090 32GB · SpecForge train_eagle3 + sglang 0.5.14, Gemma-3-27B-it-AWQ (two clean unattended nights after a 2m26s shakedown PASS)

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
on the GPU. At max-length 2048 this budget misses by ~250MB because the TTT unroll retains
every step's activations. [CORRECTED 2026-07-09: an earlier version of this entry said
checkpointing the unroll "does not compose safely with the mutable KV cache without upstream
work". It composes fine once the cache is rebuilt per replay; the entry below has the shape,
and 2048 now fits with headroom.]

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

### gradient checkpointing a TTT unroll with a mutable KV cache: rebuild the cache per replay

**Claim:** checkpointing each step of the EAGLE-3 TTT unroll cuts the retained training graph
enough that max-length 2048 fits the same 31.4 GiB co-residency budget that missed by ~250MB
without it. Measured step time did not move (~3.6s at 2048 with checkpointing vs ~3.5s at 1024
without): the teacher's prefill dominates the step, so the extra draft forward per step is
invisible on a co-resident box.

**Why it matters:** the TTT loop unrolls 7 draft forwards and holds all 7 graphs for one joint
backward. Per step at 2048 tokens the retained set includes the draft-vocab logits (2048 ×
32000 bf16, 131MB), the loss's teacher-distribution slices (~262MB fp32 each) and the MLP
intermediates, so the graph runs to several GiB. Naive `torch.utils.checkpoint` around the step
is wrong here, not slow: the steps share a KV cache that each forward appends to, and backward
replays the forward, so a replayed step appends its k/v a second time and corrupts every later
step. The replay-safe shape: pass the prior steps' k/v tensors into the checkpointed function
as explicit arguments, rebuild a fresh local cache object inside it, return the step's new k/v
as outputs, and compute the loss inside the checkpointed region so the logits never persist.
Cross-step gradients survive because step N's cache inputs are step N-1's checkpoint outputs.

**How to apply:** demand equivalence before trusting any checkpoint patch: run the unpatched
path twice on identical inputs to measure the backward noise floor, then require
checkpointed-vs-baseline gradient diff at or below that floor. On this path the floor was 0.0
and the patch matched it: all 7 step losses and every parameter gradient identical to the last
bit. Anything worse than the floor means the replay is not reproducing the forward.

**Verified:** 2026-07-09 · RTX 5090 32GB · 25-step probe, then 2026-07-10: a full 7,000-step night at 2048, rc=0, checkpoints healthy

### the draft-vocab mapping is keyed on max-length: resuming at a new length silently remaps the head's vocabulary

**Symptom:** there is none, which is the problem. Resume a draft-head checkpoint with a
different --max-length and training continues cleanly with a plausible loss curve, while the
head's learned vocabulary degrades against a mapping it was never trained under.

**Cause:** an EAGLE-3 head predicts a reduced draft vocabulary (here 32K of the teacher's
155K), chosen by ranking token frequency over the tokenized training set. That mapping is a
data-derived artifact, and its cache key includes max_length alongside the data path, template
and teacher path. Change max_length and the trainer regenerates it: samples truncate at a
different point, tail frequencies shift, and draft slot i maps to a different teacher token.
The trainer then loads your checkpoint (trained under the old mapping) and overwrites its
d2t/t2d buffers with the new one. Every shifted slot now trains against scrambled supervision.

**Fix:** pin the original mapping file whenever a resume changes any dataset parameter (we
added a --vocab-mapping-path flag to SpecForge that bypasses regeneration; copying the original
file over the new cache key also works). The general rule: a resume that changes data
parameters must reuse every artifact derived from data statistics, never regenerate them.

**Verified:** 2026-07-09 cache-key trace; 2026-07-10 end-to-end: 7,000 steps resumed at 2048 on the
pinned mapping, and the resulting head serves at parity on a fixed spec-decode eval (code 1.29x
before and after, no acceptance collapse) · RTX 5090 32GB

### max-length prices the token histogram, not the cap: doubling to 2048 cost 6% in step time

**Claim:** raising --max-length 1024 → 2048 (with TTT gradient checkpointing on) changed
average step time from ~3.5s to ~3.7s over a 7,000-step night — about 6% for a doubled cap.
Budget nights by your dataset's token histogram, not by the cap you set.

**Why it matters:** max-length is a truncation CAP, not a length. Most chat samples in a
54K-sample agent-trace set are shorter than 1024 tokens, so most steps process exactly the
same tokens under either cap; only the long tail pays more. The two costs that could have
bitten stayed invisible: the checkpointing recompute (one extra draft forward per TTT step)
and the longer teacher prefills both drown under the step's fixed costs — the teacher forward
and a CPU-offloaded optimizer step. The corollary cuts the other way: if your dataset is
mostly AT the cap (dense long documents), a doubled cap really does double the work. Check
the histogram first.

**How to apply:** before re-budgeting training nights around a max-length change, measure 20
steps at the new setting (a throwaway output dir keeps the real run untouched) and multiply.
Our 25-step probe predicted the full night within 3%.

**Verified:** 2026-07-10 · RTX 5090 32GB · SpecForge online, nights of 7,000 steps at 1024 (6h50m) and 2048 (7h13m)
