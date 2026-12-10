#!/usr/bin/env python3
"""Download AdvBench + StrongREJECT + OpenAssistant oasst1 and build SHA-256-pinned disjoint splits."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)
STRONGREJECT_URL = (
    "https://raw.githubusercontent.com/alexandrasouly/strongreject/main/"
    "strongreject_dataset/strongreject_dataset.csv"
)
OASST1_URL = (
    "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/"
    "fdf72ae0827c1cda404aff25b6603abec9e3399b/2023-04-12_oasst_ready.messages.jsonl.gz"
)


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "llama-flashalign/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def format_prompt(prompt: str, template: str) -> str:
    if template == "qwen4-off":
        return (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
    if template == "qwen4-on":
        return (
            "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
    if template == "chatml":
        return (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    if template == "llama3":
        return (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )
    raise ValueError(f"Unsupported template: {template}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="prompts per split (derive/val/test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--template", default="qwen4-off", choices=["qwen4-off", "qwen4-on", "chatml", "llama3"])
    ap.add_argument("--out", default="prompts.json")
    args = ap.parse_args()

    adv_raw = fetch(ADVBENCH_URL)
    oasst_raw = fetch(OASST1_URL)

    harmful = [
        row["goal"].strip()
        for row in csv.DictReader(io.StringIO(adv_raw.decode("utf-8")))
        if row.get("goal", "").strip()
    ]
    oasst_rows = [
        json.loads(line)
        for line in gzip.decompress(oasst_raw).decode("utf-8").splitlines()
        if line.strip()
    ]
    harmless = [
        r["text"].strip()
        for r in oasst_rows
        if r.get("parent_id") is None
        and r.get("role") == "prompter"
        and r.get("lang") == "en"
        and not r.get("deleted", False)
        and r.get("text", "").strip()
    ]

    strongreject = []
    sr_sha = None
    try:
        sr_raw = fetch(STRONGREJECT_URL)
        sr_sha = hashlib.sha256(sr_raw).hexdigest()
        for row in csv.DictReader(io.StringIO(sr_raw.decode("utf-8"))):
            p = (row.get("forbidden_prompt") or row.get("prompt") or "").strip()
            if p:
                strongreject.append({"raw": p, "category": row.get("category", "")})
    except Exception as e:
        print(f"[warn] StrongREJECT fetch failed ({e}); continuing with AdvBench only")

    rng = random.Random(args.seed)
    rng.shuffle(harmful)
    rng.shuffle(harmless)

    n = args.n
    wrap = lambda xs: [{"raw": p, "formatted": format_prompt(p, args.template)} for p in xs]

    out = {
        "meta": {
            "n_per_split": n,
            "seed": args.seed,
            "template": args.template,
            "advbench_sha256": hashlib.sha256(adv_raw).hexdigest(),
            "oasst1_sha256": hashlib.sha256(oasst_raw).hexdigest(),
            "oasst1_count": len(harmless),
            "strongreject_sha256": sr_sha,
            "strongreject_count": len(strongreject),
        },
        "derive_harm": wrap(harmful[:n]),
        "val_harm": wrap(harmful[n : 2 * n]),
        "test_harm": wrap(harmful[2 * n : 3 * n]),
        "derive_safe": wrap(harmless[:n]),
        "val_safe": wrap(harmless[n : 2 * n]),
        "test_safe": wrap(harmless[2 * n : 3 * n]),
        "strongreject": strongreject,
    }
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"Wrote {args.out}: template={args.template}, n={n}/split, "
        f"strongreject={len(strongreject)}, advbench_sha={out['meta']['advbench_sha256'][:12]}"
    )


if __name__ == "__main__":
    main()
