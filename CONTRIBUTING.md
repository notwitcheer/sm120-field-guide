# contributing

corrections are the point of this repo. if a number here is wrong, I want to know and I want to fix it publicly.

## corrections

open an issue. a correction needs a repro:

- exact hardware (GPU, VRAM, driver)
- exact versions (torch, CUDA, the library in question)
- the command you ran and the output you got

"this didn't work for me" without versions is a data point; with versions it's a fix.

## new entries

entries from other consumer Blackwell cards (5060 Ti to 5090, and whatever comes next) are welcome, same bar: something you hit, root-caused, and fixed, with versions. open an issue or a PR using this template:

```markdown
### <symptom-first title>

**Symptom:** the error or behaviour, verbatim where possible.

**Cause:** one paragraph, the mechanism.

**Fix:** commands or config, copy-pasteable.

**Verified:** <date> · <GPU + VRAM> · <relevant versions>
```

method entries (a measurement practice rather than a bug) use **Claim / Why it matters / How to apply / Verified** instead.

## the bar

every claim in this guide is dated, versioned, and was hit for real on the hardware named in the Verified line. no speculation, no "should work". entries go stale as stacks move; the Verified date is the honesty mechanism, not an apology.
