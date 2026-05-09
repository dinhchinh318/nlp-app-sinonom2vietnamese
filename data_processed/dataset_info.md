# Dataset Report: Hán-Nôm → Hán-Việt

## Quy trình xử lý
- Đọc CSV 2 cột không header: `source,target`.
- Chuẩn hóa Unicode NFC, xóa BOM/zero-width, chuẩn hóa khoảng trắng.
- Lọc dòng rỗng, quá dài/quá ngắn, source=target, source ít ký tự CJK/Nôm, tỉ lệ độ dài bất thường.
- Xóa trùng cặp source-target; tùy chọn xóa trùng source để tránh leakage giữa các split.
- Chia train/validation/test theo stratified length bins để phân phối độ dài ổn định hơn.

## Số lượng
- Raw rows: 54,848
- Valid pairs: 54,783
- Train: 43,825
- Validation: 5,479
- Test: 5,479

## Thống kê chính
```json
{
  "total_pairs": 54783,
  "unique_source": 54783,
  "unique_target": 53471,
  "source_char_length": {
    "min": 1.0,
    "p25": 6.0,
    "mean": 11.631,
    "p50": 8.0,
    "p75": 14.0,
    "p95": 31.0,
    "max": 119.0
  },
  "target_char_length": {
    "min": 1.0,
    "p25": 26.0,
    "mean": 50.451,
    "p50": 34.0,
    "p75": 60.0,
    "p95": 138.0,
    "max": 509.0
  },
  "target_token_length": {
    "min": 1.0,
    "p25": 6.0,
    "mean": 11.631,
    "p50": 8.0,
    "p75": 14.0,
    "p95": 31.0,
    "max": 119.0
  },
  "source_cjk_chars": {
    "min": 1.0,
    "p25": 6.0,
    "mean": 11.385,
    "p50": 8.0,
    "p75": 14.0,
    "p95": 31.0,
    "max": 118.0
  },
  "split_sizes": {
    "train": 43825,
    "val": 5479,
    "test": 5479
  },
  "cleaning": {
    "raw_rows": 54848,
    "after_non_empty": 54848,
    "after_length_script_filter": 54784,
    "after_pair_dedup": 54783,
    "after_source_dedup": 54783,
    "removed_total": 65
  }
}
```