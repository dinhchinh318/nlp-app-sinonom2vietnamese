"""Đánh giá model và xuất báo cáo Markdown cho Hán-Nôm -> Hán-Việt."""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from sacrebleu.metrics import CHRF, TER
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_split(data_dir: str, split: str, max_samples: int | None):
    file_map = {"train": "train.json", "validation": "val.json", "val": "val.json", "test": "test.json"}
    if split not in file_map:
        raise ValueError("split phải là train, validation/val hoặc test")
    ds = load_dataset("json", data_files={split: str(Path(data_dir) / file_map[split])})[split]
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def translate_batch(texts: List[str], model, tokenizer, device: str, max_src_len: int, max_tgt_len: int, num_beams: int) -> List[str]:
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_src_len).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_length=max_tgt_len,
            num_beams=num_beams,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def infer(ds, model, tokenizer, device: str, batch: int, max_src_len: int, max_tgt_len: int, num_beams: int):
    preds = []
    sources = list(ds["source"])
    refs = list(ds["target"])
    start = time.time()
    for i in range(0, len(sources), batch):
        preds.extend(translate_batch(sources[i:i+batch], model, tokenizer, device, max_src_len, max_tgt_len, num_beams))
        print(f"[infer] {min(i+batch, len(sources)):,}/{len(sources):,}", end="\r")
    print()
    return sources, preds, refs, time.time() - start


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_metrics(preds: List[str], refs: List[str]) -> Dict[str, float | None]:
    preds = [p.strip() for p in preds]
    refs = [r.strip() for r in refs]
    bleu = evaluate.load("sacrebleu").compute(predictions=preds, references=[[r] for r in refs])["score"]
    chrf = CHRF().corpus_score(preds, [refs]).score
    ter = TER().corpus_score(preds, [refs]).score
    exact_match = np.mean([p == r for p, r in zip(preds, refs)]) * 100
    char_acc = np.mean([1 - edit_distance(p, r) / max(len(r), 1) for p, r in zip(preds, refs)]) * 100
    try:
        meteor = evaluate.load("meteor").compute(predictions=preds, references=refs)["meteor"] * 100
    except Exception as exc:
        print(f"[warn] Không tính được METEOR: {exc}")
        meteor = None
    return {
        "BLEU": round(float(bleu), 4),
        "ChrF": round(float(chrf), 4),
        "TER": round(float(ter), 4),
        "METEOR": None if meteor is None else round(float(meteor), 4),
        "ExactMatch": round(float(exact_match), 4),
        "CharAccuracy": round(float(char_acc), 4),
    }


def make_error_samples(sources: List[str], preds: List[str], refs: List[str], n: int = 20):
    rows = []
    for src, pred, ref in zip(sources, preds, refs):
        dist = edit_distance(pred, ref)
        norm = dist / max(len(ref), 1)
        rows.append({"source": src, "prediction": pred, "reference": ref, "edit_distance": dist, "normalized_error": norm})
    rows.sort(key=lambda x: x["normalized_error"], reverse=True)
    return rows[:n]


def save_outputs(out_dir: Path, split: str, model_dir: str, metrics: Dict, sources: List[str], preds: List[str], refs: List[str], elapsed: float):
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = out_dir / f"detail_{split}_{ts}.jsonl"
    with detail_path.open("w", encoding="utf-8") as f:
        for s, p, r in zip(sources, preds, refs):
            f.write(json.dumps({"source": s, "prediction": p, "reference": r}, ensure_ascii=False) + "\n")

    samples = [{"source": s, "prediction": p, "reference": r} for s, p, r in list(zip(sources, preds, refs))[:10]]
    worst = make_error_samples(sources, preds, refs)
    summary = {
        "timestamp": ts,
        "model_dir": model_dir,
        "split": split,
        "num_samples": len(preds),
        "elapsed_sec": round(elapsed, 3),
        "metrics": metrics,
        "sample_outputs": samples,
        "worst_outputs": worst,
        "detail_file": str(detail_path),
    }
    summary_path = out_dir / f"summary_{split}_{ts}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = out_dir / f"report_{split}_{ts}.md"
    md = [
        "# Báo cáo đánh giá mô hình Hán-Nôm → Hán-Việt",
        "",
        f"- Thời điểm: `{ts}`",
        f"- Model: `{model_dir}`",
        f"- Split: `{split}`",
        f"- Số mẫu: `{len(preds):,}`",
        f"- Thời gian inference: `{elapsed:.2f}` giây",
        "",
        "## Metrics",
        "| Metric | Score | Ý nghĩa |",
        "|---|---:|---|",
        f"| BLEU | {metrics['BLEU']} | Khớp n-gram; càng cao càng tốt |",
        f"| ChrF | {metrics['ChrF']} | F-score ở mức ký tự; phù hợp chữ Hán/Nôm và tiếng Việt |",
        f"| TER | {metrics['TER']} | Translation Edit Rate; càng thấp càng tốt |",
        f"| METEOR | {metrics['METEOR']} | So khớp linh hoạt hơn BLEU; càng cao càng tốt |",
        f"| ExactMatch | {metrics['ExactMatch']} | Tỉ lệ câu dự đoán khớp hoàn toàn reference |",
        f"| CharAccuracy | {metrics['CharAccuracy']} | Độ chính xác xấp xỉ theo khoảng cách sửa ký tự |",
        "",
        "## 10 mẫu đầu ra",
    ]
    for i, x in enumerate(samples, 1):
        md += [f"### Mẫu {i}", f"- Source: `{x['source']}`", f"- Prediction: `{x['prediction']}`", f"- Reference: `{x['reference']}`", ""]
    md += ["## 20 mẫu lỗi cao nhất", "| # | Normalized error | Source | Prediction | Reference |", "|---:|---:|---|---|---|"]
    for i, x in enumerate(worst, 1):
        md.append(f"| {i} | {x['normalized_error']:.3f} | `{x['source']}` | `{x['prediction']}` | `{x['reference']}` |")
    report_path.write_text("\n".join(md), encoding="utf-8")
    return summary_path, detail_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="model_output/best_model")
    parser.add_argument("--data_dir", default="data_processed")
    parser.add_argument("--split", default="test")
    parser.add_argument("--output_dir", default="eval_results")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--max_src_len", type=int, default=128)
    parser.add_argument("--max_tgt_len", type=int, default=128)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_dir).to(device).eval()
    ds = load_split(args.data_dir, args.split, args.max_samples)
    sources, preds, refs, elapsed = infer(ds, model, tokenizer, device, args.batch, args.max_src_len, args.max_tgt_len, args.num_beams)
    metrics = compute_metrics(preds, refs)
    paths = save_outputs(Path(args.output_dir), args.split, args.model_dir, metrics, sources, preds, refs, elapsed)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print("[done]", " | ".join(map(str, paths)))


if __name__ == "__main__":
    main()
