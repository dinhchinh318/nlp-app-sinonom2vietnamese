# Hán-Nôm → Hán-Việt Machine Translation

Project này xây dựng hệ thống dịch máy từ chữ Hán/Nôm sang phiên âm Hán-Việt bằng mô hình Transformer Seq2Seq fine-tuned.

## 1. Bài toán

- Input: chuỗi Hán/Nôm, ví dụ `政治家`
- Output: phiên âm Hán-Việt, ví dụ `chính trị gia`
- Loại bài toán: Machine Translation
- Mô hình: `Helsinki-NLP/opus-mt-zh-vi` hoặc một model Seq2Seq tương thích HuggingFace

## 2. Cấu trúc thư mục

```text
.
├── data.csv
├── preprocessing.py
├── train.py
├── eval_model.py
├── app.py
├── requirements.txt
├── run_all.sh
├── data_processed/
│   ├── train.json / train.csv / train.jsonl
│   ├── val.json / val.csv / val.jsonl
│   ├── test.json / test.csv / test.jsonl
│   ├── stats.json
│   └── dataset_info.md
├── model_output/
│   ├── best_model/
│   └── training_config.json
└── eval_results/
    ├── summary_*.json
    ├── detail_*.jsonl
    └── report_*.md
```

## 3. Cài đặt

```bash
pip install -r requirements.txt
```

Nếu dùng GPU NVIDIA, cài PyTorch CUDA theo phiên bản máy của bạn từ trang PyTorch. Ví dụ:

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## 4. Preprocessing

```bash
python preprocessing.py --input data.csv --output data_processed --seed 42
```

Pipeline xử lý:

1. Đọc CSV 2 cột không header.
2. Chuẩn hóa Unicode NFC, xóa BOM/zero-width, chuẩn hóa khoảng trắng.
3. Lọc dòng rỗng, câu quá dài/quá ngắn, `source == target`, source có quá ít ký tự CJK/Nôm, tỉ lệ độ dài bất thường.
4. Xóa trùng cặp source-target; mặc định xóa trùng source để tránh leakage.
5. Chia train/validation/test theo tỉ lệ 80/10/10, stratify theo bin độ dài.
6. Xuất JSON/JSONL/CSV và báo cáo `dataset_info.md`.

Tùy chọn hữu ích:

```bash
python preprocessing.py \
  --input data.csv \
  --output data_processed \
  --max_src_len 256 \
  --max_tgt_len 512 \
  --min_cjk_ratio 0.25 \
  --max_len_ratio 8.0
```

## 5. Training

Cấu hình khuyến nghị cho GPU 4GB VRAM:

```bash
python train.py \
  --data_dir data_processed \
  --output_dir model_output \
  --epochs 5 \
  --batch 8 \
  --grad_accum 2 \
  --lr 3e-5 \
  --label_smoothing 0.1 \
  --num_beams 4
```

Kỹ thuật sử dụng:

- Transformer Seq2Seq pretrained.
- Dynamic padding bằng `DataCollatorForSeq2Seq`.
- Gradient accumulation để tăng effective batch size.
- Mixed precision FP16 khi có CUDA.
- Cosine learning-rate scheduler.
- Label smoothing.
- Early stopping theo BLEU validation.
- Lưu best model tại `model_output/best_model`.

## 6. Evaluation và báo cáo Markdown

```bash
python eval_model.py \
  --model_dir model_output/best_model \
  --data_dir data_processed \
  --split test \
  --output_dir eval_results
```

Metrics:

| Metric | Ý nghĩa |
|---|---|
| BLEU | Độ khớp n-gram, tiêu chuẩn phổ biến cho Machine Translation |
| ChrF | F-score ở mức ký tự, hợp với chữ Hán/Nôm và tiếng Việt |
| TER | Translation Edit Rate, càng thấp càng tốt |
| METEOR | So khớp linh hoạt hơn BLEU |
| ExactMatch | Tỉ lệ câu dự đoán giống hoàn toàn reference |
| CharAccuracy | Độ chính xác xấp xỉ dựa trên edit distance ký tự |

Output:

- `summary_*.json`: metrics + mẫu.
- `detail_*.jsonl`: từng câu source/prediction/reference.
- `report_*.md`: báo cáo Markdown có thể đưa vào bài nộp.

## 7. App Gradio

```bash
python app.py --model_dir model_output/best_model
```

Mở trình duyệt tại:

```text
http://127.0.0.1:7860
```

Muốn tạo link public tạm thời:

```bash
python app.py --model_dir model_output/best_model --share
```

## 8. Chạy toàn bộ pipeline

```bash
bash run_all.sh
```

## 9. Gợi ý viết báo cáo

Báo cáo nên có các mục:

1. Giới thiệu bài toán Machine Translation Hán-Nôm → Hán-Việt.
2. Mô tả dataset: số cặp câu, ví dụ dữ liệu, thống kê độ dài, cách làm sạch.
3. Mô tả split: 80/10/10, stratified theo độ dài, tránh duplicate source giữa các split.
4. Mô hình: Transformer Seq2Seq pretrained `Helsinki-NLP/opus-mt-zh-vi` và lý do chọn.
5. Training setup: epochs, batch, gradient accumulation, learning rate, scheduler, early stopping.
6. Evaluation: BLEU, ChrF, TER, METEOR, ExactMatch, CharAccuracy.
7. Demo web: app Gradio.
8. Hạn chế và hướng phát triển: thêm dữ liệu, thử NLLB/mBART, chuẩn hóa tên riêng, lọc nhiễu nâng cao.
