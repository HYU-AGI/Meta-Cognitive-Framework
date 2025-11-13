#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "6"  

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

# --------------------
# 설정값
# --------------------
DEFAULT_MODEL_KEY = "tinyllama"

MODEL_NAME_MAP = {
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "qwen2.5-14b-instruct": "Qwen/Qwen2.5-14B-Instruct",
}

OUTPUT_DIR = "./tinyllama-tuned"

MAX_LENGTH = 512          # 한 샘플 최대 토큰 길이
NUM_EPOCHS = 3
PER_DEVICE_BATCH_SIZE = 4
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.01
SEED = 42


# --------------------
# Dolly15k용 프롬프트 템플릿
# --------------------
PROMPT_WITH_CONTEXT = (
    "Below is an instruction that describes a task, "
    "paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{context}\n\n"
    "### Response:\n"
)

PROMPT_NO_CONTEXT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)


def set_seed(seed: int = SEED):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------
# Data collator (padding + labels 패딩)
# --------------------
@dataclass
class DataCollatorForCausalLM:
    tokenizer: AutoTokenizer
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # labels는 따로 빼놓고, 나머지는 tokenizer.pad로 패딩
        labels = [f["labels"] for f in features]
        for f in features:
            f.pop("labels")

        batch = self.tokenizer.pad(
            features,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        max_length = batch["input_ids"].shape[1]
        padded_labels = []
        for label in labels:
            if len(label) > max_length:
                # 혹시 모를 길이 mismatch 방지용
                label = label[:max_length]
            remainder = max_length - len(label)
            padded_labels.append(label + [-100] * remainder)

        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


# --------------------
# 전처리 함수
# --------------------
def build_prompt(example) -> str:
    instruction = example.get("instruction", "")
    context = example.get("context", "")
    if context is None:
        context = ""
    if instruction is None:
        instruction = ""

    if context.strip():
        prompt = PROMPT_WITH_CONTEXT.format(
            instruction=instruction.strip(),
            context=context.strip(),
        )
    else:
        prompt = PROMPT_NO_CONTEXT.format(
            instruction=instruction.strip(),
        )
    return prompt


def preprocess_function(example, tokenizer: AutoTokenizer):
    prompt = build_prompt(example)
    response = example.get("response", "")
    if response is None:
        response = ""

    # 모델 입력 전체 텍스트
    full_text = prompt + response + tokenizer.eos_token

    # 전체 시퀀스 토크나이즈
    tokenized_full = tokenizer(
        full_text,
        max_length=MAX_LENGTH,
        truncation=True,
    )

    # 프롬프트만 토크나이즈 (어디까지가 input/prompt 인지 계산용)
    tokenized_prompt = tokenizer(
        prompt,
        max_length=MAX_LENGTH,
        truncation=True,
    )

    input_ids = tokenized_full["input_ids"]
    labels = input_ids.copy()

    # 프롬프트 토큰 위치는 loss 계산하지 않도록 -100으로 마스킹
    num_prompt_tokens = len(tokenized_prompt["input_ids"])
    labels[:num_prompt_tokens] = [-100] * num_prompt_tokens

    tokenized_full["labels"] = labels
    return tokenized_full


# --------------------
# 메인
# --------------------
def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune TinyLlama or Qwen2.5-14B-Instruct"
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=DEFAULT_MODEL_KEY,
        choices=list(MODEL_NAME_MAP.keys()),
        help="tinyllama (default) 또는 qwen2.5-14b-instruct 중 선택",
    )
    args = parser.parse_args()

    model_key = args.base_model
    model_name = MODEL_NAME_MAP[model_key]

    print(f"Using base model: {model_key} -> {model_name}")

    set_seed(SEED)

    print("Loading tokenizer and model...")
    # Qwen2.5는 최신 transformers에 통합되어 있어서 trust_remote_code 필요 없음
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # pad token 설정 (없으면 eos로)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.eos_token_id

    # 혹시 토크나이저 vocab 크기가 바뀐 경우 대비
    model.resize_token_embeddings(len(tokenizer))

    print("Loading Dolly dataset (databricks/databricks-dolly-15k)...")
    raw_datasets = load_dataset("databricks/databricks-dolly-15k")
    full_train = raw_datasets["train"]

    # 간단히 90% train / 10% eval split
    split = full_train.train_test_split(test_size=0.1, seed=SEED)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    # 전처리 적용
    def preprocess_batch(batch):
        return preprocess_function(batch, tokenizer)

    print("Tokenizing dataset...")
    train_dataset = train_dataset.map(
        preprocess_batch,
        batched=False,
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        preprocess_batch,
        batched=False,
        remove_columns=eval_dataset.column_names,
    )

    data_collator = DataCollatorForCausalLM(tokenizer=tokenizer)

    print("Setting up training arguments...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=PER_DEVICE_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=50,
        save_strategy="epoch",
        save_total_limit=2,
        fp16=True,                  # GPU 있으면 반정밀도 사용
        gradient_accumulation_steps=1,
        dataloader_num_workers=4,
        report_to="none",
        seed=SEED,
    )

    print("Starting Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print(f"Training finished. Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
