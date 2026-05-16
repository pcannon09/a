#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------------------------
# R2 Upload
# ---------------------------------------------------------------------------
import os
import boto3
from botocore.config import Config as BotocoreConfig

R2_ACCOUNT_ID    = os.environ["R2_ACCOUNT_ID"]
R2_ACCESS_KEY_ID = os.environ["R2_ACCESS_KEY_ID"]
R2_SECRET_KEY    = os.environ["R2_SECRET_KEY"]
R2_BUCKET_NAME   = os.environ["R2_BUCKET_NAME"]
R2_PREFIX        = os.environ.get("R2_PREFIX", "llama32_3b_python_lora")


def upload_file_to_r2(local_file: str, key: str) -> None:
    client = boto3.client(
        "s3",
        endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
        aws_access_key_id=R2_ACCESS_KEY_ID,
        aws_secret_access_key=R2_SECRET_KEY,
        config=BotocoreConfig(signature_version="s3v4"),
        region_name="auto",
    )
    client.upload_file(local_file, R2_BUCKET_NAME, key)
    print(f"[R2] Uploaded: s3://{R2_BUCKET_NAME}/{key}")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"

SYSTEM_PROMPT = (
    "You are a senior Python coding assistant. "
    "Write correct, production-quality Python 3 code using best practices. "
    "Prioritize standard library unless otherwise specified. "
    "Return code first; include brief explanations only when necessary. "
    "Handle edge cases and ensure code is runnable as-is. "
    "If input is ambiguous, make minimal assumptions and proceed."
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pick_fields(example: dict) -> tuple[str, str, str]:
    instr = (
        example.get("instruction")
        or example.get("prompt")
        or example.get("question")
        or ""
    )
    inp = example.get("input") or example.get("context") or ""
    out = example.get("output") or example.get("response") or example.get("answer") or ""
    return str(instr).strip(), str(inp).strip(), str(out).strip()


def format_prompt(tokenizer, instruction: str, input_text: str = "") -> str:
    user_content = instruction
    if input_text:
        user_content = f"{instruction}\n\nInput:\n{input_text}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def batch_generate(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.95,
) -> list[str]:
    """
    Generate responses for a list of prompts in a single forward pass.

    Left-padding is required for batched autoregressive decoding: all sequences
    must be right-aligned so the model generates new tokens consistently.
    The padded input length is uniform across the batch (left-padded), so we
    can safely use inputs["input_ids"].shape[1] as the prompt offset for all
    sequences when slicing generated tokens.
    """
    device = next(model.parameters()).device

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    ).to(device)

    # With left-padding, all sequences have the same padded length, so the
    # new tokens for every sequence start at the same offset.
    prompt_lengths = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    results = []
    for seq in outputs:
        new_tokens = seq[prompt_lengths:]
        results.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path",     required=True,
                    help="Path to the fine-tuned model (or HF model ID).")
    ap.add_argument("--dataset_id",     default="iamtarun/python_code_instructions_18k_alpaca")
    ap.add_argument("--num_samples",    type=int,   default=50)
    ap.add_argument("--batch_size",     type=int,   default=16,   # CHANGED: 8 → 16 (L40S has headroom)
                    help="Generation batch size.")
    ap.add_argument("--max_new_tokens", type=int,   default=256)
    ap.add_argument("--temperature",    type=float, default=0.2)
    ap.add_argument("--top_p",          type=float, default=0.95)
    ap.add_argument("--seed",           type=int,   default=42)
    ap.add_argument("--out",            default="output/eval_samples.jsonl")
    args = ap.parse_args()

    # --- Dataset ------------------------------------------------------------
    ds    = load_dataset(args.dataset_id)
    split = ds[list(ds.keys())[0]].train_test_split(test_size=0.05, seed=args.seed)
    eval_ds = split["test"].shuffle(seed=args.seed).select(
        range(min(args.num_samples, len(split["test"])))
    )

    # --- Tokeniser ----------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left-padding is required for correct batched autoregressive generation.
    tokenizer.padding_side = "left"

    # --- Model --------------------------------------------------------------
    # SPEED: Flash Attention 2 on L40S (Ada Lovelace) for faster attention.
    # NOTE: torch.compile() intentionally omitted — causes silent failures.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2",  # ADDED
    )
    model.eval()

    # --- Generate in batches ------------------------------------------------
    all_fields  = [pick_fields(ex) for ex in eval_ds]
    all_prompts = [format_prompt(tokenizer, instr, inp) for instr, inp, _ in all_fields]

    all_generations: list[str] = []
    for start in range(0, len(all_prompts), args.batch_size):
        batch_prompts = all_prompts[start: start + args.batch_size]
        gens = batch_generate(
            model,
            tokenizer,
            batch_prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        all_generations.extend(gens)
        print(f"  generated {min(start + args.batch_size, len(all_prompts))}/{len(all_prompts)}")

    # --- Write output -------------------------------------------------------
    rows = []
    for (instr, inp, ref), gen in zip(all_fields, all_generations):
        rows.append({
            "instruction": instr,
            "input":       inp,
            "reference":   ref,
            "generation":  gen,
        })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} samples to {args.out}")

    # --- Upload eval output to Cloudflare R2 --------------------------------
    r2_key = f"{R2_PREFIX}/{Path(args.out).name}"
    upload_file_to_r2(args.out, r2_key)


if __name__ == "__main__":
    main()
