"""Fine-tune Transformer Seq2Seq cho Hán-Nôm -> Hán-Việt."""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from pathlib import Path
from typing import Dict, Any

import evaluate
import numpy as np
import torch
from datasets import DatasetDict, load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_splits(data_dir: str) -> DatasetDict:
    data_files = {
        "train": os.path.join(data_dir, "train.json"),
        "validation": os.path.join(data_dir, "val.json"),
        "test": os.path.join(data_dir, "test.json"),
    }
    for p in data_files.values():
        if not os.path.exists(p):
            raise FileNotFoundError(f"Thiếu file: {p}. Hãy chạy preprocessing.py trước.")
    ds = load_dataset("json", data_files=data_files)
    print(f"[data] train={len(ds['train']):,} val={len(ds['validation']):,} test={len(ds['test']):,}")
    return ds


def tokenize_dataset(ds: DatasetDict, tokenizer, max_src_len: int, max_tgt_len: int, num_proc: int) -> DatasetDict:
    def tok(batch):
        model_inputs = tokenizer(batch["source"], max_length=max_src_len, truncation=True)
        labels = tokenizer(text_target=batch["target"], max_length=max_tgt_len, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return ds.map(tok, batched=True, remove_columns=["source", "target"], num_proc=num_proc, desc="tokenize")


def build_metrics(tokenizer):
    bleu = evaluate.load("sacrebleu")

    def compute(eval_preds) -> Dict[str, float]:
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        pred_text = tokenizer.batch_decode(preds, skip_special_tokens=True)
        label_text = tokenizer.batch_decode(labels, skip_special_tokens=True)
        pred_text = [p.strip() for p in pred_text]
        refs = [[r.strip()] for r in label_text]
        return {"bleu": round(bleu.compute(predictions=pred_text, references=refs)["score"], 4)}

    return compute


def make_training_args(**kwargs) -> Seq2SeqTrainingArguments:
    """Tương thích nhiều version transformers."""
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    params = sig.parameters

    # transformers mới dùng eval_strategy, bản cũ dùng evaluation_strategy
    if "eval_strategy" in params and "evaluation_strategy" in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")
    elif "evaluation_strategy" not in params and "evaluation_strategy" in kwargs:
        kwargs.pop("evaluation_strategy")

    # Loại các tham số mà version transformers hiện tại không hỗ trợ
    kwargs = {k: v for k, v in kwargs.items() if k in params}

    return Seq2SeqTrainingArguments(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Helsinki-NLP/opus-mt-zh-vi")
    parser.add_argument("--data_dir", default="data_processed")
    parser.add_argument("--output_dir", default="model_output")
    parser.add_argument("--epochs", type=float, default=5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.06)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--max_src_len", type=int, default=128)
    parser.add_argument("--max_tgt_len", type=int, default=128)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_proc", type=int, default=2)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--resume_from_checkpoint", default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16 = device == "cuda"
    print(f"[device] {device.upper()} | fp16={fp16}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    ds = load_splits(args.data_dir)
    tokenized = tokenize_dataset(ds, tokenizer, args.max_src_len, args.max_tgt_len, args.num_proc)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8 if fp16 else None)

    train_args = make_training_args(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        label_smoothing_factor=args.label_smoothing,
        lr_scheduler_type="cosine",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=100,
        predict_with_generate=True,
        generation_max_length=args.max_tgt_len,
        generation_num_beams=args.num_beams,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        save_total_limit=2,
        fp16=fp16,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    )

    trainer_kwargs: Dict[str, Any] = dict(
        model=model,
        args=train_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=collator,
        compute_metrics=build_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )
    sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "processing_class" in sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print("[eval] Test set")
    test_out = trainer.predict(tokenized["test"])
    print(test_out.metrics)

    best_dir = Path(args.output_dir) / "best_model"
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    config = vars(args).copy()
    config.update({"device": device, "fp16": fp16, "test_metrics": {k: float(v) if isinstance(v, (int, float, np.floating)) else str(v) for k, v in test_out.metrics.items()}})
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "training_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] Best model: {best_dir}")


if __name__ == "__main__":
    main()
