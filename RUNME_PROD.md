# Production bf16 LoRA run

## Install

pip install -U "transformers>=4.41" datasets peft accelerate sentencepiece safetensors boto3

## Train

accelerate launch --mixed_precision bf16 output/train_llama32_3b_python_lora_production.py

## Eval

python output/eval_codegen.py --model_path output/llama32_3b_python_lora
