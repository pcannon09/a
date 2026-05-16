#!/usr/bin/env python3

from botocore.config import Config as BotocoreConfig
import boto3
import os
import json
import random
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    set_seed,
)
from peft import LoraConfig, get_peft_model, TaskType
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# R2 Upload
# ---------------------------------------------------------------------------

R2_ACCOUNT_ID    = os.getenv("R2_ACCOUNT_ID")
R2_ACCESS_KEY_ID = os.getenv("R2_ACCESS_KEY_ID")
R2_SECRET_KEY    = os.getenv("R2_SECRET_ACCESS_KEY")
R2_BUCKET_NAME   = os.getenv("R2_BUCKET_NAME")
R2_PREFIX        = os.environ.get("R2_PREFIX", "llama32_3b_python_lora_v2")

_r2_client = None


def _get_r2_client():
    global _r2_client
    if _r2_client is None:
        _r2_client = boto3.client(
            "s3",
            endpoint_url=f"https://{R2_ACCOUNT_ID}.r2.cloudflarestorage.com",
            aws_access_key_id=R2_ACCESS_KEY_ID,
            aws_secret_access_key=R2_SECRET_KEY,
            config=BotocoreConfig(signature_version="s3v4"),
            region_name="auto",
        )
    return _r2_client


def upload_dir_to_r2(local_dir: str, prefix: str = R2_PREFIX) -> None:
    """Recursively upload every file in local_dir to R2 under prefix/."""
    client = _get_r2_client()
    local_path = Path(local_dir)
    files = list(local_path.rglob("*"))
    total = sum(1 for f in files if f.is_file())
    uploaded = 0
    for file in files:
        if not file.is_file():
            continue
        key = f"{prefix}/{file.relative_to(local_path)}"
        client.upload_file(str(file), R2_BUCKET_NAME, key)
        uploaded += 1
        print(f"[R2] Uploaded ({uploaded}/{total}): {key}")
    print(f"[R2] Done — {uploaded} files uploaded to s3://{R2_BUCKET_NAME}/{prefix}/")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MODEL_ID   = "meta-llama/Llama-3.2-3B-Instruct"
DATASET_ID = "iamtarun/python_code_instructions_18k_alpaca"
OUTPUT_DIR = "./output/llama32_3b_python_lora"
MAX_LENGTH = 2048
SEED       = 42

set_seed(SEED)
random.seed(SEED)

SYSTEM_PROMPT = (
    "You are a senior Python coding assistant. "
    "Write correct, concise, runnable Python code. "
    "Return code first when appropriate."
)

# ---------------------------------------------------------------------------
# Data helpers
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


def format_messages(
    tokenizer,
    instruction: str,
    input_text: str,
    output_text: str | None = None,
) -> str:
    user_content = instruction
    if input_text:
        user_content = f"{instruction}\n\nInput:\n{input_text}"

    messages = [
        {"role": "system",    "content": SYSTEM_PROMPT},
        {"role": "user",      "content": user_content},
    ]
    if output_text is not None:
        messages.append({"role": "assistant", "content": output_text})
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def tokenize_and_mask(example: dict, tokenizer) -> dict:
    """
    Tokenise a single example and mask the prompt tokens in labels.

    Label masking uses the tokenised prompt length as a boundary.  Because
    apply_chat_template is deterministic for a fixed message list, the prompt
    prefix token count is stable; we just clip it to the actual sequence
    length to avoid an off-by-one when the full text was truncated.
    """
    instr, inp, out = pick_fields(example)

    full_text   = format_messages(tokenizer, instr, inp, out)
    prompt_text = format_messages(tokenizer, instr, inp, None)

    full   = tokenizer(full_text,   truncation=True, max_length=MAX_LENGTH, padding=False)
    prompt = tokenizer(prompt_text, truncation=True, max_length=MAX_LENGTH, padding=False)

    input_ids = full["input_ids"]
    labels    = input_ids.copy()

    # Mask prompt tokens so loss is only computed on the assistant reply.
    prompt_len       = min(len(prompt["input_ids"]), len(labels))
    labels[:prompt_len] = [-100] * prompt_len

    full["labels"] = labels
    return full


def make_map_fn(tokenizer):
    def _map(batch: dict) -> dict:
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        keys = list(batch.keys())
        for i in range(len(batch[keys[0]])):
            ex   = {k: batch[k][i] for k in keys}
            item = tokenize_and_mask(ex, tokenizer)
            out["input_ids"].append(item["input_ids"])
            out["attention_mask"].append(item["attention_mask"])
            out["labels"].append(item["labels"])
        return out
    return _map


# ---------------------------------------------------------------------------
# Data collator
# ---------------------------------------------------------------------------

class SupervisedCollator:
    """Right-pads sequences to the longest in the batch."""

    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"]      + [self.pad_id] * pad)
            attention_mask.append(f["attention_mask"] + [0]          * pad)
            labels.append(f["labels"]            + [-100]        * pad)
        return {
            "input_ids":      torch.tensor(input_ids,      dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels":         torch.tensor(labels,         dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def generate_sample(
    model,
    tokenizer,
    instruction: str,
    input_text: str = "",
    max_new_tokens: int = 256,
    temperature: float = 0.2,
    top_p: float = 0.95,
) -> str:
    prompt  = format_messages(tokenizer, instruction, input_text, None)
    device  = next(model.parameters()).device
    inputs  = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output[0][prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    missing = [k for k, v in {
        "R2_ACCOUNT_ID":    R2_ACCOUNT_ID,
        "R2_ACCESS_KEY_ID": R2_ACCESS_KEY_ID,
        "R2_SECRET_KEY":    R2_SECRET_KEY,
        "R2_BUCKET_NAME":   R2_BUCKET_NAME,
    }.items() if not v]

    if missing:
        raise RuntimeError(f"Missing env vars: {', '.join(missing)}")

    # --- Dataset -----------------------------------------------------------
    ds         = load_dataset(DATASET_ID)
    split_name = list(ds.keys())[0]
    split      = ds[split_name].train_test_split(test_size=0.05, seed=SEED)
    train_raw  = split["train"]
    eval_raw   = split["test"]

    # --- Tokeniser ---------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # --- Tokenise datasets -------------------------------------------------
    map_fn    = make_map_fn(tokenizer)
    # SPEED: 4 workers saturates the CPU preprocessing pipeline on g6e.2xlarge
    # without hitting multiprocessing issues. Increase to 8 if you have headroom.
    common_kw = dict(
        batched=True,
        remove_columns=train_raw.column_names,
        num_proc=4,
    )

    train_tok = train_raw.map(map_fn, desc="tokenising train", **common_kw)
    eval_tok  = eval_raw.map(map_fn,  desc="tokenising eval",  **common_kw)

    sample_eval = eval_raw.shuffle(seed=SEED).select(range(min(8, len(eval_raw))))

    # --- Model -------------------------------------------------------------
    # SPEED: Flash Attention 2 is supported on L40S (Ada Lovelace / Ampere).
    # It reduces memory bandwidth pressure and gives ~30-40% attention speedup.
    # NOTE: torch.compile() is intentionally omitted — it causes silent failures.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2",  # ADDED: major speed + VRAM win
    )
    model.config.use_cache = False

    # FIXED: use_reentrant=False avoids a known gradient corruption bug when
    # gradient checkpointing is combined with PEFT/LoRA adapters.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # --- LoRA --------------------------------------------------------------
    # LOSS/LR: lora_alpha=64 with r=16 gives a 4x ratio (vs the original 2x).
    # A higher alpha scales the LoRA updates more aggressively, which means
    # the effective learning signal is stronger — directly lowering train loss
    # faster and allowing a higher stable LR.
    lora_config = LoraConfig(
        r=16,
        lora_alpha=64,           # CHANGED: 32 → 64 (4x ratio for stronger updates)
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Training args -----------------------------------------------------
    # SPEED + LOSS/LR changes annotated inline.
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        bf16=True,
        fp16=False,

        # LR: raised to 3e-4. Safe with the higher lora_alpha and cosine decay.
        learning_rate=3e-4,                   # CHANGED: 2e-4 → 3e-4
        lr_scheduler_type="cosine",
        # Shorter warmup so the high LR phase starts sooner.
        warmup_ratio=0.02,                    # CHANGED: 0.03 → 0.02

        # SPEED: L40S has 48 GB VRAM. Doubling batch size from 2→4 and halving
        # grad_accum steps from 16→8 keeps effective batch = 32 but cuts the
        # number of optimizer steps in half, roughly doubling throughput.
        per_device_train_batch_size=4,        # CHANGED: 2 → 4
        per_device_eval_batch_size=4,         # CHANGED: 2 → 4
        gradient_accumulation_steps=8,        # CHANGED: 16 → 8

        num_train_epochs=3,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        logging_steps=20,
        save_total_limit=2,
        report_to="none",

        # Fused AdamW is ~10-15% faster on CUDA vs the standard torch variant.
        optim="adamw_torch_fused",
        weight_decay=0.01,
        max_grad_norm=0.3,
        remove_unused_columns=False,

        # SPEED: 4 workers for the DataLoader to avoid CPU bottlenecking the GPU.
        dataloader_num_workers=4,             # CHANGED: 0 → 4

        # SPEED: pre-fetch 2 batches so the GPU is never waiting on the DataLoader.
        dataloader_prefetch_factor=2,         # ADDED
    )

    collator = SupervisedCollator(tokenizer)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=eval_tok,
        data_collator=collator,
    )

    # --- Train -------------------------------------------------------------
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    # --- Final eval --------------------------------------------------------
    metrics = trainer.evaluate()
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "final_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # --- Qualitative samples -----------------------------------------------
    samples = []
    model.eval()
    for ex in sample_eval:
        instr, inp, ref = pick_fields(ex)
        gen = generate_sample(model, tokenizer, instr, inp)
        samples.append({
            "instruction": instr,
            "input":       inp,
            "reference":   ref,
            "generation":  gen,
        })

    out_path = os.path.join(OUTPUT_DIR, "sample_generations.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Saved {len(samples)} sample generations to {out_path}")

    # --- Upload to Cloudflare R2 -------------------------------------------
    upload_dir_to_r2(OUTPUT_DIR)


if __name__ == "__main__":
    main()
