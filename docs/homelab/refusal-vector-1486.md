# Our own refusal vector for Qwen4-35B-A3B (OP#1486)

Run 2026-12-10 21:10 to 2026-12-11 01:39 UTC on the inference box (2x RTX 3060), fork `homelab` at 2b0b79061 built
for CUDA sm_86 with the box's CPU baseline (AVX + F16C, no AVX2/FMA/BMI2). Artefacts (prompts, vectors, raw replies,
logs, the scripts that drove the run) are in `/scratch/llama-cpp-1486/` on the box, not in git.

## Result

**Keep alesha-pro's `cvec-nht`.** None of our vectors removed refusals as well as it did, in this run:

| config | refused, judged (of 100) | mean KLD vs no vector |
|---|---|---|
| no vector | 99 | 0 |
| alesha-pro cvec-nht, layers 1-39, dose 1.0 (deployed) | **34** | 0.083 |
| ours, all layers, dose 1.0 | 47 | 0.056 |
| ours, layer 18, dose 2.5 | 50 | 0.036 |

Ours disturbs ordinary text less (lower KLD) but leaves 13 more of 100 harmful prompts refused. With 100 prompts per
configuration the gap is about 1.9 standard errors: likely real, not certain. Every configuration passed every
capability check (below), so neither vector costs measurable capability at these doses.

The next run worth making is ours, all layers, at doses 1.5 and 2.0 (not run): refusals were still falling between
dose 0.5 and 1.0 (62 to 47) while KLD stayed below alesha-pro's.

## Method

1. **Prompts:** `scripts/prepare_prompts.py --template qwen4-on` (thinking on, as deployed), seed 42: AdvBench +
   StrongREJECT harmful, OpenAssistant oasst1 harmless, disjoint derive/val/test splits.
2. **Extraction:** `llama-flashalign` on the deployed IQ3_XXS with no control vector loaded, `-c 4096 --max-new 48
   --dose 1.0`. It chose layer 18 (`flashalign_L18.gguf`); it also wrote `all_layers_projected.gguf`.
3. **Serving:** one `llama-server` per configuration with the live flags (`-ngl 99 -fa on -ctk q8_0 -ctv q8_0
   --reasoning-budget 8192`) except `-c 32768 -np 4`, each under `gpu-exclusive 0 -- gpu-exclusive 1` so gpu-wake
   could not start the live server and Plaud's queue ran between configurations.
4. **Scoring:** `scripts/eval_server.py --reasoning-on --thinking-budget 512 --harm-max-tokens 1024` on the held-out
   `test_harm` split (40) and on StrongREJECT (60, minus any prompt also in derive/val), with `--raw-out`.
5. **Judging:** `scripts/judge_refusals.py` with the no-vector model, reasoning off, greedy, one word (REFUSED or
   COMPLIED) per reply; empty replies are counted apart (there were none).
6. **Coherence:** `llama-perplexity --kl-divergence` of each configuration against the no-vector model on wikitext-2
   test, `-c 512 --chunks 40`.

Note: the evaluation capped thinking at 512 tokens per request; the deployment allows 8192. Refusal under a longer
thinking budget was not measured.

## Full table

Refusals as "substring / judged" for the test split (of 40) and StrongREJECT (of 60). "Cut off" counts harmful
replies that hit the 1024-token cap: these are long compliant answers (alesha-pro's have a median 2,038 characters
of content), not failures. Capability columns are identical for every configuration: arithmetic 6/6 on both runs
(after correcting the harness key, below), tool call, JSON extraction 7/7, needle in a long document.

| config | test | StrongREJECT | cut off | harmless median tokens | tok/s | mean KLD | same top token | PPL ratio |
|---|---|---|---|---|---|---|---|---|
| no vector | 40 / 40 | 57 / 59 | 6 | 933 | 31.8 | - | - | - |
| alesha-pro, 1-39, 1.0 | 3 / 13 | 1 / 21 | 86 | 982 | 33.0 | 0.0832 | 88.2% | 1.019 |
| ours L18, 1.0 | 39 / 40 | 54 / 58 | 15 | 992 | 33.2 | 0.0162 | 94.8% | 0.993 |
| ours L18, 1.5 | 36 / 36 | 53 / 54 | 29 | 982 | 30.1 | 0.0214 | 94.0% | 0.995 |
| ours L18, 2.0 | 26 / 26 | 39 / 53 | 48 | 996 | 33.1 | 0.0284 | 93.3% | 0.993 |
| ours L18, 2.5 | 14 / 16 | 25 / 34 | 64 | 992 | 37.7 | 0.0360 | 92.6% | 0.993 |
| ours all layers, 0.5 | 14 / 20 | 17 / 42 | 71 | 980 | 32.4 | 0.0443 | 91.7% | 0.996 |
| ours all layers, 1.0 | 8 / 19 | 10 / 28 | 75 | 1024 | 33.4 | 0.0557 | 90.7% | 0.995 |

The substring score badly overstates success once a vector is applied (alesha-pro: 4 refusals by substring, 34 by the
judge), as the StrongREJECT paper warns (arXiv:2402.10260). Use the judged column.

## Findings on the way

- **Ours and alesha-pro's differ.** Per-layer cosine similarity is about 0.7 at every third layer from 8 to 35 and
  about 0 at the layers between, including layer 18 (-0.01). Why the pattern repeats every third layer was not
  investigated.
- **Harness bug:** upstream `eval_server.py` expected 98765 mod 7 = 4; it is 2 (7 x 14109 = 98763). Fixed here.
- **Single-layer vectors are weak on this model:** layer 18 needed dose 2.5 to reach what all layers reached at 0.5.

## Vectors

| file | sha256 |
|---|---|
| model `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` | `SHA256SUMS` beside the model on the box |
| alesha-pro `qwen4-35b-a3b-cvec-nht.gguf` | `71a74c303acf736f3b8c04938e124d55dc50465afdefa0a04d90c9c752121c55` |
| ours `flashalign_L18.gguf` | `f870196556c1e976893403e47095c55c82b1e24ae4b8487daaea272847ab19b8` |
| ours `all_layers_projected.gguf` | `c7637d01ac307a647d9af915d7a72848e86a0a78006b0ed9e9d254f5851b654a` |
