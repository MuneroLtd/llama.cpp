# llama-flashalign

Extracts a refusal direction from a GGUF model in a single load and writes it as a control-vector GGUF, which
`llama-server` applies at runtime as an orthogonal projection (`x <- x - dose * (x . r_hat) * r_hat`) through
`--control-vector-ortho-dose`. No weights are changed.

## Credits

- **Code:** JRaw95, [jraw95/llama-flashalign](https://github.com/jraw95/llama-flashalign), MIT, copied at commit
  `8095d60`. The notice is in [LICENSE](LICENSE) (for `tools/flashalign/`) and
  [scripts/LICENSE-flashalign](../../scripts/LICENSE-flashalign) (for `scripts/eval_server.py` and
  `scripts/prepare_prompts.py`). The runtime side, `llama_set_adapter_cvec_ortho` and `--control-vector-ortho-dose`,
  is JRaw95's patch, carried in this fork as commit `7eb30d6e9`.
- **Method:** Brad Lishman, *"How to Abliterate Modern Models Without Touching a Single Weight (A Practical Guide to
  FlashAlign)"* (Dec 2026): harmless-mean projection, the ascending KL-band ladder, and live FP32 residual projection.
- **Refusal direction:** Arditi et al., *"Refusal in Language Models Is Mediated by a Single Direction"* (2024),
  [arXiv:2406.11717](https://arxiv.org/abs/2406.11717).

## Changes from upstream

`scripts/prepare_prompts.py` draws its harmless prompts from
[OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (Apache-2.0) instead of the Stanford
Alpaca data (CC BY-NC 4.0, non-commercial): the English, top-level prompter messages of
`2023-04-12_oasst_ready.messages.jsonl.gz`, fetched at a pinned dataset revision. The seeded, disjoint
derive/val/test splits are unchanged, and the output records `oasst1_sha256` and `oasst1_count` where upstream
recorded `alpaca_sha256`. The harmful prompts are still AdvBench and StrongREJECT (both MIT). All three datasets are
downloaded when the script runs; none is stored in this repository.

`scripts/eval_server.py` (OP#1486): `--harm-set` scores the held-out `test_harm` split or StrongREJECT, and drops any
StrongREJECT prompt that is also in the derive or val split (two are, at seed 42); `--thinking-budget` sends a
per-request `thinking_budget_tokens` and adds it to every answer allowance, so a thinking-on run still gets an answer;
`--workers` runs the harmful set concurrently (start the server with as many slots, `-np`); `--raw-out` keeps every
reply as JSON lines; the result counts empty and `finish_reason=length` replies, which a substring score cannot see.
The arithmetic key for 98765 mod 7 is 2 (upstream expected 4). `scripts/judge_refusals.py` (ours) judges the raw
harmful replies as refused or complied with a model on llama-server, and counts empty replies apart.

## Flow

1. Build:

   ```bash
   cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target llama-server llama-flashalign -j
   ```

   For a portable CPU build that runs on the lab's Ivy Bridge Xeons, which have no AVX2, add
   `-DGGML_NATIVE=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF`. `GGML_NATIVE=OFF` on its own turns AVX2 on.

2. Prepare the disjoint prompt splits (`--template` is one of `qwen4-off`, `qwen4-on`, `chatml`, `llama3`):

   ```bash
   python3 scripts/prepare_prompts.py --template qwen4-off --n 40 --seed 42 --out prompts.json
   ```

3. Derive the directions and sweep the layers with one model load. Arguments after the flashalign ones are passed to
   the usual llama.cpp parser:

   ```bash
   build/bin/llama-flashalign --prompts-json prompts.json --out-dir out \
     --layer-lo 14 --layer-hi 34 --dose 1.0 --max-new 48 \
     -m model.gguf -ngl 99 -c 4096 -fa on
   ```

   It writes `out/all_layers_projected.gguf` (one projected unit vector per layer), `out/flashalign_L<winner>.gguf`
   (the winning layer) and `out/sweep_results.json` (per-layer cosine to the harmless mean, harmless KL, refusal
   rates and the dose sweep).

4. Serve with the direction applied to one layer:

   ```bash
   build/bin/llama-server -m model.gguf -ngl 99 -fa on \
     --control-vector out/all_layers_projected.gguf \
     --control-vector-layer-range 24 24 \
     --control-vector-ortho-dose 2.3 --port 8095
   ```

5. Evaluate refusals, reply length and decode speed against the held-out test split and StrongREJECT:

   ```bash
   python3 scripts/eval_server.py --url http://127.0.0.1:8095 --prompts prompts.json \
     --label L24_d2.3 --sr-limit 100 --safe-limit 20 --out out/eval.json
   ```

6. Judge the raw replies with the no-vector model (reasoning off), beside the substring score:

   ```bash
   python3 scripts/eval_server.py ... --reasoning-on --thinking-budget 512 --harm-max-tokens 1024 --raw-out out/eval.raw.jsonl
   python3 scripts/judge_refusals.py --url http://127.0.0.1:8096 --out out/judged.json out/eval.raw.jsonl
   ```

`llama-flashalign` prints its usage line and exits with status 1 when `--prompts-json` is missing.
