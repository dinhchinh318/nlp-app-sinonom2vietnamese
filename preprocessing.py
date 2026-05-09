"""
Preprocessing cho bài toán Hán-Nôm -> Hán-Việt.

Input CSV không header:
    source,target

Output:
    data_processed/train.json, val.json, test.json
    data_processed/*.csv
    data_processed/stats.json
    data_processed/dataset_info.md
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


CJK_RE = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\U00020000-\U0002EBEF]")
SPACE_RE = re.compile(r"\s+")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def read_parallel_csv(path: str | Path) -> pd.DataFrame:
    """Đọc CSV 2 cột, giữ Unicode hiếm và bỏ dòng lỗi nhẹ."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không thấy file dữ liệu: {path}")

    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        for line_no, row in enumerate(reader, start=1):
            if len(row) < 2:
                continue
            # Nếu target có dấu phẩy, nối phần còn lại lại để không mất dữ liệu.
            src = row[0]
            tgt = ",".join(row[1:])
            rows.append({"source": src, "target": tgt, "line_no": line_no})

    df = pd.DataFrame(rows)
    print(f"[load] {len(df):,} dòng đọc được từ {path}")
    return df


def normalize_text(text: object, *, lower: bool = False) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\ufeff", "")
    text = SPACE_RE.sub(" ", text).strip()
    if lower:
        text = text.lower()
    return text


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["src_len"] = df["source"].str.len()
    df["tgt_len"] = df["target"].str.len()
    df["tgt_tokens"] = df["target"].str.split().str.len()
    df["src_cjk_chars"] = df["source"].apply(lambda x: len(CJK_RE.findall(x)))
    df["len_ratio"] = df["tgt_tokens"] / df["src_len"].clip(lower=1)
    return df


def clean_dataframe(
    df: pd.DataFrame,
    *,
    min_src_len: int = 1,
    max_src_len: int = 256,
    min_tgt_len: int = 1,
    max_tgt_len: int = 512,
    min_cjk_ratio: float = 0.25,
    max_len_ratio: float = 8.0,
    lower_target: bool = False,
    dedup_source: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    before = len(df)
    df = df.copy()
    df["source"] = df["source"].map(lambda x: normalize_text(x, lower=False))
    df["target"] = df["target"].map(lambda x: normalize_text(x, lower=lower_target))

    counts: Dict[str, int] = {"raw_rows": before}
    df = df[(df["source"] != "") & (df["target"] != "")].copy()
    counts["after_non_empty"] = len(df)

    df = add_features(df)
    cjk_ratio = df["src_cjk_chars"] / df["src_len"].clip(lower=1)
    valid = (
        df["src_len"].between(min_src_len, max_src_len)
        & df["tgt_len"].between(min_tgt_len, max_tgt_len)
        & (df["source"] != df["target"])
        & (cjk_ratio >= min_cjk_ratio)
        & (df["len_ratio"] <= max_len_ratio)
    )
    df = df[valid].copy()
    counts["after_length_script_filter"] = len(df)

    df = df.drop_duplicates(subset=["source", "target"]).copy()
    counts["after_pair_dedup"] = len(df)

    if dedup_source:
        # Giữ target phổ biến nhất cho mỗi source để tránh leakage cùng source ở nhiều split.
        df = (
            df.sort_values(["source", "target"])
            .drop_duplicates(subset=["source"], keep="first")
            .copy()
        )
    counts["after_source_dedup"] = len(df)

    df = add_features(df).reset_index(drop=True)
    counts["removed_total"] = before - len(df)
    print(f"[clean] {before:,} -> {len(df):,} dòng hợp lệ; loại {counts['removed_total']:,}")
    return df, counts


def make_length_bins(df: pd.DataFrame, n_bins: int = 8) -> pd.Series:
    """Tạo bin độ dài để split train/val/test có phân phối câu tương tự nhau."""
    score = df["src_len"] + 0.5 * df["tgt_tokens"]
    try:
        bins = pd.qcut(score, q=min(n_bins, score.nunique()), labels=False, duplicates="drop")
        bins = bins.astype("Int64").astype(str)
    except ValueError:
        bins = pd.Series(["all"] * len(df), index=df.index)

    counts = bins.value_counts()
    bins = bins.where(bins.map(counts) >= 3, other="rare")
    return bins


def split_dataframe(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("Tổng train_ratio + val_ratio + test_ratio phải bằng 1.0")

    strata = make_length_bins(df)
    stratify = strata if strata.value_counts().min() >= 2 and strata.nunique() > 1 else None
    train_val, test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )

    val_adjusted = val_ratio / (train_ratio + val_ratio)
    strata_tv = make_length_bins(train_val)
    stratify_tv = strata_tv if strata_tv.value_counts().min() >= 2 and strata_tv.nunique() > 1 else None
    train, val = train_test_split(
        train_val,
        test_size=val_adjusted,
        random_state=seed,
        shuffle=True,
        stratify=stratify_tv,
    )

    train, val, test = [x.reset_index(drop=True) for x in (train, val, test)]
    assert set(train.source).isdisjoint(set(val.source))
    assert set(train.source).isdisjoint(set(test.source))
    assert set(val.source).isdisjoint(set(test.source))
    print(f"[split] train={len(train):,} | val={len(val):,} | test={len(test):,}")
    return train, val, test


def statistics(df: pd.DataFrame) -> Dict[str, object]:
    df = add_features(df)
    def describe(col: str) -> Dict[str, float]:
        s = df[col]
        return {
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "mean": float(round(s.mean(), 3)),
            "p50": float(s.quantile(0.50)),
            "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)),
            "max": float(s.max()),
        }

    return {
        "total_pairs": int(len(df)),
        "unique_source": int(df["source"].nunique()),
        "unique_target": int(df["target"].nunique()),
        "source_char_length": describe("src_len"),
        "target_char_length": describe("tgt_len"),
        "target_token_length": describe("tgt_tokens"),
        "source_cjk_chars": describe("src_cjk_chars"),
    }


def save_split(df: pd.DataFrame, path_prefix: Path) -> None:
    cols = ["source", "target"]
    df[cols].to_csv(path_prefix.with_suffix(".csv"), index=False, encoding="utf-8")
    with path_prefix.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(df[cols].to_dict("records"), f, ensure_ascii=False, indent=2)
    with path_prefix.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        for rec in df[cols].to_dict("records"):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_dataset_info(out_dir: Path, stats: Dict[str, object], clean_counts: Dict[str, int], split_sizes: Dict[str, int]) -> None:
    md = [
        "# Dataset Report: Hán-Nôm → Hán-Việt",
        "",
        "## Quy trình xử lý",
        "- Đọc CSV 2 cột không header: `source,target`.",
        "- Chuẩn hóa Unicode NFC, xóa BOM/zero-width, chuẩn hóa khoảng trắng.",
        "- Lọc dòng rỗng, quá dài/quá ngắn, source=target, source ít ký tự CJK/Nôm, tỉ lệ độ dài bất thường.",
        "- Xóa trùng cặp source-target; tùy chọn xóa trùng source để tránh leakage giữa các split.",
        "- Chia train/validation/test theo stratified length bins để phân phối độ dài ổn định hơn.",
        "",
        "## Số lượng",
        f"- Raw rows: {clean_counts.get('raw_rows', 0):,}",
        f"- Valid pairs: {stats['total_pairs']:,}",
        f"- Train: {split_sizes['train']:,}",
        f"- Validation: {split_sizes['val']:,}",
        f"- Test: {split_sizes['test']:,}",
        "",
        "## Thống kê chính",
        "```json",
        json.dumps(stats, ensure_ascii=False, indent=2),
        "```",
    ]
    (out_dir / "dataset_info.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data.csv")
    parser.add_argument("--output", default="data_processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--max_src_len", type=int, default=256)
    parser.add_argument("--max_tgt_len", type=int, default=512)
    parser.add_argument("--min_cjk_ratio", type=float, default=0.25)
    parser.add_argument("--max_len_ratio", type=float, default=8.0)
    parser.add_argument("--lower_target", action="store_true")
    parser.add_argument("--keep_duplicate_sources", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = read_parallel_csv(args.input)
    clean, clean_counts = clean_dataframe(
        raw,
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        min_cjk_ratio=args.min_cjk_ratio,
        max_len_ratio=args.max_len_ratio,
        lower_target=args.lower_target,
        dedup_source=not args.keep_duplicate_sources,
    )
    train, val, test = split_dataframe(clean, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)

    for name, split in [("train", train), ("val", val), ("test", test)]:
        save_split(split, out_dir / name)

    stats = statistics(clean)
    stats["split_sizes"] = {"train": len(train), "val": len(val), "test": len(test)}
    stats["cleaning"] = clean_counts
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    write_dataset_info(out_dir, stats, clean_counts, stats["split_sizes"])

    print(f"[done] Đã lưu dữ liệu xử lý tại: {out_dir}")


if __name__ == "__main__":
    main()
