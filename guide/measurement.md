# honest measurement

The traps that make benchmark numbers wrong, and the guards that catch them. Most of these are hardware-agnostic; every one of them was hit and verified on a single RTX 5090. Harness code for many of the guards lives in [llm-bench-rig](https://github.com/notwitcheer/llm-bench-rig); published reports and corrections in the [rtx-5090-benchmarks](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks) dataset.

### a 16k-prompt TTFT can be derived from a depth sweep within 4%, but only the served lane measures it: 16384 / pp512@d8192

**Claim:** for a fully resident dense model, the time to first token on a 16k-token prompt is close to `16384 / pp512@d8192` (prefill throughput measured by llama-bench at 8,192 tokens of depth). Qwen3.8-27B Q6_K: derived 5.3 s, measured 5.47 s cold on a real 16k system prompt through llama-server (p50 of 8); Gemma 4 31B Q4_0: derived 4.5 s, measured 5.28 s. Direction of the error is always the same: the estimate is optimistic, because prefill slows as the prompt grows and pp512 at 8k depth is faster than the average rate over 0 to 16k.

**Addendum 2026-09-09 (same day, after the served run under expert offload):** the 4% band holds for resident models only. Qwen3.8-Flash-Next UD-Q2_K_XL at `--n-cpu-moe 22` derives to 19.8 s (pp512@d8192 = 826 tok/s) and measures **29.4 s** cold on the same 16k prompt, stable within 0.4 s across five flag sets, so the derivation is optimistic by 1.5x when the experts live in system RAM: CPU-side prefill degrades with depth faster than a single 8k probe shows. Under offload, only the served number counts; the derived one is a floor. Source: `results/qwen3-8-flash-next-ud-q2-k-xl/recipe/*.summary.json`, 2026-09-09 12:44 to 13:16 CEST.

**Why it matters:** every board quotes tg128 on an empty context; a coding agent hands the model 10k to 20k tokens and then decodes against them. Two numbers matter more than tg128 for that user: the cold TTFT on the long prompt, and decode speed with that prompt in cache. The derived figure lets a whole board of existing depth sweeps be backfilled with a TTFT column without a single new GPU run; the served number is the truth for any row you actually publish a recipe for. Warm TTFT (prefix cached) is a different quantity again: 0.12 s on Qwen, 0.36 s on Gemma at identical question sizes, so the model's attention layout shows up in what cache reuse costs.

**How to apply:** publish both, labelled: an estimate with a tilde when it is derived, a measured value when the served lane ran (`--sys-tokens 16384` cold and warm, prompt sized with the server's `/tokenize` so the token count is identical across models). Never quote a derived TTFT for an offload row: its prefill is RAM-bandwidth and cache-state dependent (see the page-cache entry in serving).

**Verified:** 2026-09-09 · RTX 5090 32GB · llama.cpp b10371, `dataset/speed_at_depth.csv` and `reports/recipes/` in llm-bench-rig

### a +0.3% daily-canary delta is not a finding: interleave arms, rotate order, spend reps

**Symptom:** a daily speed canary (fixed model, greedy 64-token decode) read 888.73 tok/s on one day's llama.cpp build and 891.47 on the next. Real speedup from a CUDA commit in between, or noise?

**Cause:** two single samples taken on different days confound build, thermal state, clock behaviour and plain run-to-run variance. Diffing them proves nothing in either direction.

**Fix:** the protocol that settled it: rebuild both exact SHAs, stop the resident server, and interleave reps A,B,A,B in one session (5 per arm): 887.43±0.75 vs 889.06±1.16, suggestive but not conclusive. Escalate by building arm C at the single suspect CUDA commit between them, then run 50 reps per arm with the within-cycle order rotated every rep, because a fixed A,B,C order confounds arm with "ran third while the card was hottest". Verdict: 888.28±1.42 / 888.63±1.03 / 888.45±1.30. The 2.7 tok/s delta was noise; no commit in the window changed sm_120 decode. The economics are the point: each rep costs about a second, so 150 reps bought certainty for three minutes of measurement. Spend reps, not arguments. Two guards worth stealing: verify the checkout SHA before building each arm (a depth-1 fetch of a wrong ref fails silently), and a bash footgun met live: under `set -u`, `local a=$1 b=$AB/$a` dies, because bash expands every word of a `local` statement before assigning any of them; keep `local` declarations on separate lines.

**Verified:** 2026-07-25 · RTX 5090 32GB · llama.cpp 67b9b0e7 vs c588c4f4 vs c5a4a0bb, CUDA 13.2

### the first prompt after server spin-up contaminates a baseline: one warmup outlier moved a mean 9%

**Symptom:** in a spec-decode release bench, base/prose read 54.8 tok/s while every sibling base workload sat at 59.4 to 59.6, on the same engine and the same decode path. Every prose speedup ratio in the table was inflated by it (a 1.29x cell was really ~1.18x against a clean base).

**Cause:** the first request after spin-up pays compile, allocation and cache warmup: 7.32s for 256 tokens against 4.29s for the seven prompts that followed. With only 8 prompts per cell, one 70%-slower sample shifts the mean by ~9%.

**Fix:** fire one discarded warmup request per config before timing, or report medians. And cross-check any cell whose base deviates from its sibling workloads: same engine and decode path means base rates should agree to under 1%, so a divergent base is a measurement bug until proven otherwise.

**Verified:** 2026-08-07 · RTX 5090 32GB · sglang 0.5.14 release bench, 8 prompts/cell

### "prompt cache off" wasn't: repeat-run latencies are not independent samples

**Symptom:** a needle-recall sweep launched llama-server with `--cache-ram 0` (comment in the script: "prompt cache OFF") and ran each probe twice. Run 1 took 307 to 597s per probe; run 2 took 55 to 61s. A ~10x gap on identical prompts.

**Cause:** `--cache-ram 0` limits the RAM prompt-cache, but same-slot KV prefix reuse for an identical prompt still short-circuits most of the prefill.

**Fix:** recall results (found / not found) are unaffected, but only run-1 latencies measure prefill. Never average repeat runs into a latency number, and never claim "cache disabled" without checking the run-2 to run-1 time ratio: if it is far below 1, some reuse survived your flags.

**Verified:** 2026-07-16 · RTX 5090 (CPU-only run, -ngl 0) · llama.cpp

### training-log metrics are single-sample noise: curve conclusions need fixed-config eval points

**Symptom:** the acceptance metric in a training run's progress bar reads 0.25 at the end of
one night and bounces between 0.09 and 0.25 when sampled at checkpoints through the next —
which "shows" the model getting worse, then better, then worse, inside a run whose eval
numbers are actually stable.

**Cause:** the per-step metrics in a training progress bar (loss, accuracy, acceptance) are
instantaneous values for THAT batch. At batch size 1 they are one conversation's difficulty,
not a trend: an easy sample prints 0.36, a hard one 0.09, and any point you quote from the
log is a lottery draw. It gets worse when a data parameter changes mid-run (we doubled
max-length between nights): the metric's own distribution shifts, so even a smoothed log
curve is no longer comparing like with like.

**Fix:** put curve points on a FIXED eval, not the log: same engine config, same prompts,
same decode settings, only the checkpoint changes (ours: sglang EAGLE3, chain 3/1/4, greedy,
256 tokens, three fixed workloads — step-7000 vs step-14000 is then a real comparison). Log
metrics are for spotting divergence during the night, nothing else. And when a run parameter
changes mid-training, annotate the regime change on every curve you publish; the points
before and after it carry a confound no smoothing removes.

**Verified:** 2026-07-10 · RTX 5090 32GB · SpecForge online training log vs fixed sglang smoke, steps 7000/14000

### per-op VRAM from nvidia-smi is polluted by PyTorch's caching allocator

**Symptom:** every operation after the first large one reports the same flat VRAM number from nvidia-smi. In a resolution sweep, every cell after one 2048² image generation read 31.7GB, including a 512² generation that genuinely needs about 20GB.

**Cause:** PyTorch's caching allocator holds its high-water mark and does not return reserved memory to the OS between operations, so nvidia-smi reports the retained peak for every later operation rather than each operation's own footprint.

**Fix:** call `torch.cuda.reset_peak_memory_stats()` before each operation and read `torch.cuda.max_memory_allocated()` after it. That counter tracks bytes actually allocated to tensors (persistent weights plus the operation's activation peak) and is immune to the retained cache. It reads slightly lower than nvidia-smi, since it excludes reserved memory, fragmentation and the CUDA context (roughly 0.5-1GB). Keep a global nvidia-smi sample as secondary context; report the torch counter as the per-op number. This changed a real finding: a 2048² generation's true peak was 28.8GB, about 4GB of headroom on a 32GB card, where the polluted reading implied almost none.

A sibling trap for CLI benchmarks: `llama-bench` loads and unloads the model around each sub-test, so a before/after nvidia-smi reading catches an empty GPU (~2MiB). Poll in a background thread during the run to capture the true peak (weights plus KV at the longest context).

**Verified:** 2026-07-06 · RTX 5090 32GB · caught in a text-to-image resolution sweep, and earlier in llama-bench speed runs

### a parallel-decode speedup is only a consumer win if it is memory-cheap

**Claim:** when a paper claims N× autoregressive throughput from a new decoding mechanism, price the memory it costs before pricing the speed.

**Why it matters:** one diffusion-style parallel decoder (Nemotron-TwoTower) buys 2.42× by holding two full 30B backbones co-resident (126GB bf16): the denoiser cross-attends into a live context tower, so the pair can neither share weights nor run sequentially. That is datacenter-only by construction, and custom `trust_remote_code` architectures usually have no quantised release to rescue the fit. Speculative decoding buys the same multiplier for a draft head of roughly 0-2GB: measured on one RTX 5090, MTP 2.13×, DFlash 2.19×, EAGLE-3 1.69×. Same speedup, around 60× less extra memory.

**How to apply:** two checks. First, what must be resident: anything that doubles the weights (a second tower, a frozen teacher, a parallel denoiser) fails consumer arithmetic before you download a byte. Second, the baseline: parallel-decode speedups are usually quoted against plain autoregressive decoding with no speculative decoding; against a tuned AR + spec-decode server the marginal win mostly closes.

**Verified:** 2026-07-03 · arithmetic on the published checkpoints, plus RTX 5090 spec-decode measurements

### the agent harness is a first-class variable: it can invert a model ranking

**Claim:** an agentic-coding score is a property of the model and the harness together, strongly enough that the same two models can swap rank when only the harness changes.

**Why it matters:** a coding fine-tune measured against its own base on 12 real SWE-bench Verified bugs, in a full model × harness 2×2 (same bugs, same quant, same server, only model and harness vary): under a strict native tool-calling loop, base 7, tune 5; under a lenient third-party harness, base 7, tune 8. The apparent regression was a harness artifact. The tune emits tool-call JSON with literal unescaped newlines in multi-line shell commands; a strict parser rejects it with a server error and the model burns its step budget on retries. A forgiving harness tolerates the same output and the bug gets fixed. A vendor number measured in a lenient scaffold (tolerant tool parsing, generous iteration budget) does not transfer to a strict neutral loop, and the gap is usually tool-call robustness rather than reasoning.

**How to apply:** before calling a model worse than its base on an agentic anchor, run the 2×2: the same model in a strict native loop and in a lenient harness. A strict-loop deficit that vanishes under leniency is output-format fragility, not a capability gap. And read the resolved sets, not just the counts: when two harnesses differ in stopping rule (a step cap against a wall-clock cap), a one-bug count delta can be a budget casualty. Check which bugs moved and why before declaring a win.

**Verified:** 2026-06-26 · RTX 5090 · 12-bug SWE-bench Verified subset, llama.cpp b9653, Q4_K_M, thinking off

### a saturated synthetic benchmark is blind to transfer claims; protocol-match before reusing a baseline

**Claim:** a synthetic benchmark that saturates near its ceiling cannot separate models, so a flat score neither confirms nor denies a training-transfer claim. Real-task anchors are where such claims live or die.

**Why it matters:** a model whose training was claimed to transfer to agentic tasks (+3.4-12.8%) scored identically to its base on a saturated synthetic tool-calling board (97.5 against 97.5, inside a ~2-point band across the whole board). A 30-bug SWE-bench Verified anchor did separate them: 14/30 against the base's 16/30, with more give-ups (13 empty patches against 10).

**How to apply:** reuse a banked baseline number for a derivative-versus-base comparison only under protocol match: the same quantisation (flag even minor deltas) and the same thinking mode. A thinking-on gain is a separate, untested question; state that it scopes your null rather than refuting the paper.

**Verified:** 2026-06-25 · RTX 5090 · 30-bug SWE-bench Verified, official grading harness

### verify the accuracy gain, not that training ran

**Claim:** a training objective can optimise cleanly while capability stays flat. The loss curve is not the result.

**Why it matters:** reproducing a one-example entropy-minimisation paper (claimed +24.7 on Qwen2.5-Math-7B): mean per-token entropy fell 0.098 → 0.035, exactly as designed, yet MATH500 moved +2.0 at the peak step and then collapsed back to the base score, and AMC23 fell 2.5 points. The base reproduced the paper's own number (53.4 measured against 53.0 claimed), so the pipeline was sound. Context that should raise your prior: Qwen-Math bases gain roughly +21 on MATH500 from random rewards (Spurious Rewards, arXiv 2506.10947), so an "unsupervised, one example, huge gain" result on that family is elicitation-shaped until proven otherwise.

**How to apply:** verify the accuracy transfers, not just that the loss fell; distribution sharpening is not learning. Reproduce the base under the exact protocol first, because a low baseline inflates the delta. The strong falsification is a different base family, where a spurious effect does not transfer. State scope honestly: a consumer-GPU LoRA null does not refute a full-param, multi-GPU claim.

**Verified:** 2026-06-24 · RTX 5090 32GB · MATH500 + AMC23, the authors' grader, LoRA (full-param training does not fit 32GB)

### bf16 greedy decode is non-deterministic at exact logit ties

**Symptom:** a token-identical losslessness check between two greedy runs of the same model fails on a handful of tokens (8 of 46,080 in the measured case), at positions that move between runs.

**Cause:** at exact bf16 logit ties (top-2 logits bitwise equal, gap 0.000) argmax breaks the tie by CUDA reduction order, which varies with the forward-pass tensor shape. A speculative-decode arm appends draft tokens, changes the shape, and a few ties resolve differently; greedy path-dependence then carries the divergence forward. The model is genuinely indifferent at those positions; the flaw is in the oracle, a separate bf16 greedy run.

**Fix:** verify losslessness modulo ties. For each divergence, recompute the target's top1-top2 logit gap at that position and assert it is within bf16 noise (true ties are 0.0; anything up to ~0.5 observed). A confident disagreement, meaning a large gap, is a real bug. Separately, cap the emitted sequence at exactly the requested length and truncate at EOS: a partial-chunk overshoot past `max_new` silently inflates tok/s.

**Verified:** 2026-06-24 · RTX 5090 · Qwen3-8B bf16, greedy, prompt-lookup and cache-based speculative decoding

### a "compatibility fix" re-release can heal real capability regressions

**Claim:** a re-release advertised as a stability or compatibility fix can restore weights-level behaviour, not just plumbing. Re-bench it.

**Why it matters:** one such re-release recovered both measured regressions of the earlier tune against its base, at matched quant, thinking mode and temperature: the degraded speculative draft head climbed from a flat 1.4-1.6× back to 1.9-2.3× (back onto the base's curve), and real SWE-bench resolve returned to base parity, recovering the exact bug the earlier version lost. Static quality and the synthetic agentic score never moved through any of this.

**How to apply:** treat sibling re-releases as new models on the axes that matter (real-bug resolve, drafter acceptance); the cheap axes will not show you the difference.

**Verified:** 2026-06-23 · RTX 5090 · matched Q6_K, thinking off, temperature 0, same harness both sides

### headroom-check the testbed before benchmarking an adaptive-sampling method

**Claim:** before benchmarking any self-consistency-family method (adaptive sampling, early stopping, confidence-based halting), confirm that self-consistency actually beats single-sample accuracy on your intended testbed.

**Why it matters:** on a capable small model (Gemma-3-4B-it, GSM8K, temperature 1.0), SC@16 equalled pass@1 at 85% (n=20, mean winning-vote share 0.89). The model is reliably right or reliably wrong per question; majority voting cannot rescue the misses. Any method whose value is "preserves the SC gain at lower cost" is trivially confirmed on such a testbed, because there is no gain to preserve. This is not a sampling bug: the samples do vary (vote shares 0.56-1.0). It is a real property of stronger small models.

**How to apply:** run SC-versus-pass@1 first; proceed only where SC genuinely wins (harder maths sets, or a higher-variance model). The 45-minute headroom scout killed a 2-3 hour dead-end build.

**Verified:** 2026-06-23 · RTX 5090 · Gemma-3-4B-it, GSM8K, 16 samples, n=20

### an anchor can predict across the model zoo and still be blind within a base family

**Claim:** a correlation measured across heterogeneous models does not transfer to siblings of one base. Check both regimes before trusting a cheap score as a proxy.

**Why it matters:** across 13 models spanning architectures, a synthetic agentic score predicted real SWE-bench resolve at Pearson r=0.65 / Spearman ρ=0.76. Within five same-base coding tunes of one 27B, the synthetic scores sat in a 2.4-point band while real resolve spanned 11-20/30: within-cohort ρ=0.10. The cheap score ranks a 90-point model below a 98-point one across the zoo, and cannot rank siblings at all. The within-family regime is exactly the one a fine-tune buyer is in.

**How to apply:** report the cross-zoo and within-family correlations separately. And never fold a different-base model into a same-base cohort: one wrong-base point manufactured a false within-cohort correlation (0.10 → 0.62).

**Verified:** 2026-06-22 · RTX 5090 · 13-model recompute on the [agentic-score-leaderboard](https://huggingface.co/datasets/witcheer/agentic-score-leaderboard) anchor

### drafter survival and capability are independent axes a fine-tune moves separately

**Claim:** fine-tuning re-rolls a model's speculative draft head, and whether the drafter survives says nothing about whether capability survived, in either direction. Bench the drafter as its own leg on any fine-tune of an MTP-shipping model.

**Why it matters:** one tune kept its MTP head fully healthy (1.90× prose / 2.17× code / 2.36× repetitive text, squarely in its base's 1.8-2.2× range) yet regressed on real bug-fixing (17/30 against the base's 19/30). Another degraded the drafter to a flat 1.4-1.6× and also scored below base. A third preserved both. In the measured cohort, tunes trained on real agent traces preserved drafter acceptance where synthetic-distill tunes degraded it: the same provenance split that showed up in capability.

**How to apply:** measure same-weights with speculative decoding on and off, across workloads (prose, code, repetitive text). The healthy pattern climbs with output predictability; a flat curve across workloads is the degradation tell.

**Verified:** 2026-06-22 · RTX 5090 · llama-server self-speculative MTP, matched quants across the cohort

### a synthetic agentic score cannot separate same-base coding tunes; ask which traces, not just whether they were real

**Claim:** synthetic tool-calling scores are uninformative-to-anti-correlated with real bug-fixing across fine-tunes of one base, and training-data provenance is the variable that tracks capability. But provenance is finer-grained than "real against synthetic".

**Why it matters:** three coding tunes of the same 27B base, same harness: synthetic agentic scores within a 2.4-point band (97.6-100), real SWE-bench Verified resolve spanning 11 → 17 → 20/30 against the base's 19. The tune with the lowest static quality average had the best real resolve, and it was the only one trained on real (non-synthetic) agent traces. Then the caveat arrived: a later tune built from real traces of a different agent and task distribution still regressed (17/30 against 19/30, give-ups up). Real traces are the right ingredient, not a guarantee; which traces, on which task distribution, decides it.

**How to apply:** bench a coding tune controlled against its actual base on a real-bug anchor. Never let a synthetic board, a static quality average, or the "agentic coder" label rank same-base tunes.

**Verified:** 2026-06-17 (three-tune cohort) and 2026-06-22 (real-trace counter-example) · RTX 5090 · 30-bug SWE-bench Verified

### decompose quantisation from post-training before claiming a regression, and verify which base

**Claim:** when a fine-tune ships at only one quant, bench the base at that same quant before attributing any gap to the training. And when a leaderboard carries multiple same-family bases, confirm which one your comparison point belongs to.

**Why it matters:** a Q4-only tune compared against a Q6 base looked like a broad regression. Running the base at Q4 as well showed the quant step cost the base only one real bug and 0.42 synthetic points, so roughly 70% of the apparent synthetic gap was quantisation, and the large real-bug drop was the genuine post-training effect. A second conflation was caught pre-publish: the board held a dense 27B base at 98.61 and a 35B MoE sibling at 99.58; picking the wrong one inflated the measured "quant cost" three-fold.

**How to apply:** a matched-quant control is mandatory for any quant-only release. Read the slug, not the family name.

**Verified:** 2026-06-17 · RTX 5090 · matched Q4_K_M and Q6_K controls, same harness

### an "agentic" distillation can regress a model below its own base

**Claim:** a distilled "agentic coder" label is a hypothesis, not a result. Measure controlled against the actual base before trusting it.

**Why it matters:** one 35B tune (a reasoning distill followed by agentic-trace SFT) declined monotonically as each training stage was added, on the synthetic board (99.58 → 97.92 → 96.25) and on real bugs (base 19/30 → tune 11/30), with give-ups nearly doubling (9 → 16 empty patches). The vanilla base tied the board's best real resolve. SFT on ~12M tokens of one developer's assistant sessions narrowed the policy toward a cautious trace style rather than toward solving.

**How to apply:** the give-up rate (empty-patch count) separates "genuinely worse" from "harness bug": if the model lands some gradeable patches, the tooling works and the empties are behavioural. A regression with doubled give-ups is real.

**Verified:** 2026-06-16 · RTX 5090 · controlled three-way at the same Q5_K_M, same harness

### ARC-Challenge is reasoning-gated: think-off understates reasoning models by ~35 points there

**Claim:** benchmarking a reasoning model with thinking disabled understates it heavily on ARC-Challenge and barely at all on generative tasks.

**Why it matters:** the same model scored 60.2% on ARC-Challenge think-off and ~95% think-on (38/40 spot check), because ARC-Challenge is the subset selected to require multi-step reasoning and a "respond with just the letter" protocol denies the model its working. GSM8K was unaffected either way (95.8%): it is generative, so the model writes its solution regardless of the flag.

**How to apply:** the diagnostic is an inversion: ARC-C scoring below MMLU is abnormal (comparable models score 89-98% on the same harness), so suspect the thinking regime before the model. If you publish a think-off board for cross-model comparability, footnote the reasoning-gated benchmarks; do not fudge the average and do not hide the number.

**Verified:** 2026-06-15 · RTX 5090 · reasoning-token model, think-on spot check n=40

### a vendor's self-published benchmark number is not free calibration

**Claim:** a self-reported score measured under a different protocol cannot be plotted on your axis.

**Why it matters:** a vendor claimed 67.6% SWE-bench Verified, measured on the full 500-instance set in their own scaffold. The local anchor is a 30-hardest-bug subset driven by a neutral loop: different difficulty and a different driver. The point would sit far off the line for spurious reasons. The same model landed last on the local synthetic board, and that tension is unresolvable without a same-protocol run.

**How to apply:** flag the honest gap instead of planting a fake calibration point. The distinct case that IS a finding: a vendor number measured same-protocol that fails to reproduce.

**Verified:** 2026-06-15 · protocol analysis, no GPU run required

### PrefixLM models silently lose ~26 points in standard harnesses

**Symptom:** a PrefixLM-trained model scores far below its claim in a standard evaluation harness, with no error anywhere. Measured: GSM8K 79.5% with the correct protocol, 53.5% without (n=200, greedy).

**Cause:** PrefixLM training expects `token_type_ids=1` over the prompt. No standard harness passes it, and omitting it degrades silently.

**Fix:** pass the model's documented protocol exactly (chat markers, `token_type_ids` set to ones over the prompt, greedy decoding), and capture raw generations so re-scoring is offline. Expect wildly divergent community numbers for any PrefixLM release; the low ones measure the harness. While you are pricing such a model, price its architecture too: one 1.2B latent-recurrence model invokes layers 128 times per forward, decodes at 42.9 tok/s bf16 (like a ~5B dense), holds 4× the usual KV per token, and with no llama.cpp architecture support has no quant rescue. Small recurrent models price like mid-size dense ones.

**Verified:** 2026-06-12 · RTX 5090 · 1.2B PrefixLM + latent-recurrence model, GSM8K n=200

### the synthetic-to-real agentic gap is persistence under ambiguity, and a new axis has to earn its place

**Claim:** an axis that rewards calling a mutating tool when instructed does not predict real fix-committing. Every new synthetic axis is a hypothesis to test against your real anchor, and dropped from the headline score if it fails.

**Why it matters:** a state-verified "commit the fix" axis was built and run across seven models. Folding its commit rate into the composite score made the real-world correlation worse (Pearson 0.50 → 0.41). The tell: one model scored 100% on synthetic commit-when-told yet resolved the fewest real bugs (4/30). When a task says "call the tool with X", a fluent tool-driver just does it. The skill that fixes hard bugs is deciding, unprompted, that a fix is done, and acting on it. A deterministic instruction cannot fake that.

**How to apply:** build the axis, measure it against the anchor, publish nothing if it does not earn its way in. Honest negatives are findings; keep the axis as a diagnostic.

**Verified:** 2026-06-10 · RTX 5090 · 7 models × 30-bug SWE-bench Verified anchor

### tighten a benchmark expecting to lose your prettiest number, then publish the correction

**Claim:** an underpowered validation produces flattering correlations. Re-run it properly, expect the number to fall, and publish the revision.

**Why it matters:** an early 4-model, 12-easy-bug anchor put synthetic-versus-real at Pearson r=0.96. The properly powered re-run (7 models × 30 harder bugs) halved it: r=0.50, Spearman ρ=0.68, with 5 of 7 models at the exact predicted rank. The refined reading: the synthetic score predicts rank, not rate, because it measures tool-driving, not fix-committing.

**How to apply:** at small n (~7 points), report Spearman plus leave-one-out, never Pearson alone: one outlier swung Pearson between 0.50 and 0.80 depending on inclusion. Before blaming your harness for a low scorer, check whether it produced any gradeable output: partial success proves the tooling, so the failures belong to the model, and a high empty-patch count is a give-up tell rather than a parse failure. Operationally, SWE-bench grading pulls prebuilt Docker Hub images and runs on CPU, so GPU generation and grading decouple and you can regrade at any time. Publishing the downward revision openly, next to the original, is the credibility play.

**Verified:** 2026-06-10 · RTX 5090 · 7 models × 30 bugs, official swebench harness; correction published in the rtx-5090-benchmarks dataset

### error recovery discriminates agentic models, and long-context reach is two independent abilities

**Claim:** single-call function-calling benchmarks miss the axes where agentic models actually differ on consumer hardware.

**Why it matters:** three measured separations. First, error recovery: when a tool returns an error with a hint in it, six of seven models adapted and recovered 5-6/6 tasks; the leanest, most tool-efficient model on the board recovered 2/6. Happy-path efficiency and brittleness co-occur. Second, long-context reach factors into room and retrieval, and models fail each separately: one dense 30B OOMs outright at 128K on a 32GB card, while another 30B serves 128K comfortably and then finds 0/2 needles. Split every "reaches 128K" claim into fits and finds. Third, small and merged models punch up: an 18B community merge outscored 30-48B models on tool use while using the least VRAM.

**How to apply:** harness-robustness checklist from the same work: numeric answer checkers must tolerate a trailing sentence full stop and thousands separators; mock tools must tolerate paraphrases, or capable models loop to the step cap on wording your mock does not match; guard per-task exceptions so one server error scores one failed task instead of voiding the model's whole run; avoid safety-tripwire framings (key exfiltration), which measure refusal rather than capability. One cheap guard before any download: `strings libllama.so | grep -i <arch>` tells you whether your llama.cpp build supports a model's architecture before you pull multiple GB.

**Verified:** 2026-06-09 · RTX 5090 · 7-model agentic board, 40 tasks plus a separate long-context axis

### four fine-tuning measurement rules

**Claim:** a measured fine-tune gain is only as good as the harness discipline around it. The delta is the claim, and it needs the identical harness on both sides.

**How to apply:** four rules, each paid for. One: align the training prompt to the evaluation prompt. This single lever turned a flat 1B GSM8K result into +4.67; training on raw queries was flat, and the same-prompt format with the answer-marker ending unlocked the gain. Two: a falling loss is not a capability gain; it often only moves format and style. Three: a capable model scoring absurdly low is the harness, not the model. A broken answer extractor that returned nothing on correct "The answer is: X" outputs once manufactured a fake 20-point regression. Four: always capture raw generations, so a scoring bug re-scores offline in seconds without re-running the GPU.

**Why it matters:** every rule above was learned from a wrong number that looked publishable.

**Verified:** 2026-06-05 · RTX 5090 · QLoRA SFT and GRPO runs on 1-4B models

### parameters store facts, not reasoning

**Claim:** shrinking within a model family hits knowledge far harder than reasoning. Pick small models by workload, not by a quality average.

**Why it matters:** a 31B → 12B ablation inside one family, same quant, same thinking mode, same seed: GSM8K −1.1 and ARC-Challenge −3.6 (reasoning roughly intact) against MMLU −8.9 and HellaSwag −10.4 (recall collapses), with code in the middle at roughly −8. The deleted parameters are mostly stored facts; the reasoning circuitry is cheap to keep.

**How to apply:** the same "6-point drop" is fatal for an agent if it lands on reasoning and irrelevant if it lands on trivia you can retrieve. Add retrieval and the knowledge gap shrinks toward the small model.

**Verified:** 2026-06-03 · RTX 5090 · Gemma 4 31B against 12B, Q6_K, think-off, seed 42

### generative code-eval harnesses understate models by up to 4×

**Symptom:** a capable model bombs HumanEval (scores of 10-46%) while acing GSM8K and ARC on the same harness. After the harness fix, the same captured generations score 94-98%.

**Cause:** three independent, silent eval-path bugs. One: running `.strip()` on the response destroys the leading indentation of a code body's first line, and downstream re-indentation produces IndentationError. Two: stop-sequences such as `\ndef ` truncate inline-reasoning models mid-reasoning, before any code is emitted; models with a separate reasoning channel escape, which hides the bug. Three: program assembly must handle body-only and full-function completions, and models disagree even about body indentation conventions. One model wrote the first body line flush-left and later lines at absolute indent; a uniform +4 re-indent broke 119 of 164 problems.

**Fix:** validate, never guess. Generate candidate assemblies (full function as-is, verbatim body, relative +4, absolute-with-first-line-drop) and take the first that passes `compile()`. Use compile rather than ast.parse, since it also catches a `return` left at module scope. Preserve per-line indentation when trimming whitespace. Drop code stop-sequences and raise max_tokens for inline reasoners. Capture raw generations always: the assembly path is pure, so one capture lets you fix the harness and re-score with zero GPU time. Measured impact: 22 → 98 and 46 → 94 on two models, and one published claim built on the broken number had to be publicly corrected. Corollary: never publish a leaderboard that mixes corrected and uncorrected harness scores; every rank below the top tier becomes meaningless.

**Verified:** 2026-06-04 · RTX 5090 · HumanEval generative harness; correction published in the rtx-5090-benchmarks dataset

### thinking models return empty content at low max_tokens

**Symptom:** `content` comes back empty with `finish_reason=length`, and the model scores zero on questions it can answer.

**Cause:** models with a reasoning channel produce 500-2000 tokens of reasoning before committing an answer. At max_tokens=256 the reasoning truncates and the answer never arrives.

**Fix:** set max_tokens to 2048 or higher for quality benchmarks, and fall back to parsing `reasoning_content` when `content` is empty. The same mechanism breaks LLM-as-judge calls: with reasoning on, the whole budget goes to the reasoning channel and the rubric JSON never arrives, so run judges with thinking disabled. Rubric scoring needs no chain of thought.

**Verified:** RTX 5090 · llama-server chat completions, reasoning-channel models

### lm_eval loglikelihood tasks fail against llama-server

**Symptom:** `KeyError: 'token_logprobs'` on MMLU, ARC-Challenge and HellaSwag when pointing lm_eval at a llama-server endpoint.

**Cause:** llama-server's `/v1/completions` returns the current OpenAI logprobs format (a `content` array with per-token `logprob`); lm_eval expects the legacy `token_logprobs` array. The `echo` parameter lm_eval relies on is also unsupported. Unfixed upstream as of May 2026.

**Fix:** generative (generate_until) tasks work: use `--model local-chat-completions` with `base_url` set to the full endpoint path (`http://127.0.0.1:PORT/v1/chat/completions`; it is not treated as a prefix) plus `--apply_chat_template`, and install `lm-eval[api]` (plus transformers for tokenizer loading). For the loglikelihood tasks, a custom generative evaluator is the practical path on a llama.cpp stack.

**Verified:** May 2026 · llama-server + lm-evaluation-harness

### long-context and loop evals fail silently unless you size and gate them

**Symptom:** every long-context item scores 0 with no visible error; or a multi-step loop eval reports capable models completing in one step, which defeats its purpose.

**Cause:** two separate integrity holes. If `ctx_size` merely equals the needle depth, the full prompt (system prompt, tool documentation, haystack, question) overflows the window, the server returns HTTP 400, and the harness records a zero. And if a loop eval's completion check is a literal substring the model can guess, capable models emit the goal action immediately without ever observing a tool result.

**Fix:** size the context above depth + system prompt + generation budget + margin, and build the haystack to depth minus overhead, so "depth" means total context filled. Calibration went from 0/2 to 2/2 needles on the fix. For loop evals, make the goal require a non-guessable value the model can only obtain by observing a prior tool result; average steps went from 1.0 to 3.0 once a single inlined block could no longer contain the answer.

**Verified:** RTX 5090 · llama-server long-context and multi-step agentic evaluations

