"""Gradio demo app cho mô hình Hán-Nôm -> Quốc Ngữ."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


MAX_HISTORY_ITEMS = 20
SUPPORTED_FILE_EXTENSIONS = {".txt", ".csv"}

APP_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}
.app-header {
    padding: 26px 30px;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
    margin-bottom: 18px;
}
.app-header h1 {
    margin: 0 0 8px 0;
    font-size: 32px;
    letter-spacing: 0;
    color: #111827;
}
.app-header p {
    margin: 0;
    max-width: 880px;
    color: #4b5563;
    font-size: 16px;
    line-height: 1.55;
}
.panel {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 16px;
    background: #ffffff;
}
.compact-note {
    color: #4b5563;
    font-size: 14px;
}
"""


def load_model(model_dir: str):
    if not Path(model_dir).exists():
        raise FileNotFoundError(f"Không thấy model_dir={model_dir}. Hãy train trước hoặc trỏ đúng thư mục best_model.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer, device


def format_text_status(
    device: str,
    elapsed: float,
    input_chars: int,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
) -> str:
    return (
        f"Hoàn thành | Device: {device.upper()} | Thời gian xử lý: {elapsed:.2f}s | "
        f"Số ký tự đầu vào: {input_chars} | "
        f"num_beams={int(num_beams)}, max_new_tokens={int(max_new_tokens)}, "
        f"no_repeat_ngram_size={int(no_repeat_ngram_size)}"
    )


def format_file_status(
    filename: str,
    line_count: int,
    elapsed: float,
    device: str,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
) -> str:
    return (
        f"Hoàn thành | File: {filename} | Số dòng đã dịch: {line_count} | "
        f"Tổng thời gian: {elapsed:.2f}s | Device: {device.upper()} | "
        f"num_beams={int(num_beams)}, max_new_tokens={int(max_new_tokens)}, "
        f"no_repeat_ngram_size={int(no_repeat_ngram_size)}"
    )


def translate_single_text(
    text: str,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    model,
    tokenizer,
    device: str,
    max_src_len: int,
) -> str:
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_src_len).to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            num_beams=int(num_beams),
            max_new_tokens=int(max_new_tokens),
            no_repeat_ngram_size=int(no_repeat_ngram_size),
            early_stopping=True,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


def render_text_history(history: list[dict] | None) -> list[list[str]]:
    rows = []
    for item in history or []:
        rows.append(
            [
                item.get("created_at", ""),
                item.get("source", ""),
                item.get("translation", ""),
                item.get("elapsed", ""),
                item.get("num_beams", ""),
                item.get("max_new_tokens", ""),
                item.get("no_repeat_ngram_size", ""),
            ]
        )
    return rows


def render_file_history(history: list[dict] | None) -> list[list[str]]:
    rows = []
    for item in history or []:
        rows.append(
            [
                item.get("created_at", ""),
                item.get("filename", ""),
                item.get("line_count", ""),
                item.get("elapsed", ""),
                item.get("result_file", ""),
            ]
        )
    return rows


def add_text_history(
    history: list[dict] | None,
    source: str,
    translation: str,
    elapsed: float,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
) -> list[dict]:
    record = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "translation": translation,
        "elapsed": f"{elapsed:.2f}s",
        "num_beams": int(num_beams),
        "max_new_tokens": int(max_new_tokens),
        "no_repeat_ngram_size": int(no_repeat_ngram_size),
    }
    return [record] + list(history or [])[: MAX_HISTORY_ITEMS - 1]


def add_file_history(
    history: list[dict] | None,
    filename: str,
    line_count: int,
    elapsed: float,
    result_file: str,
) -> list[dict]:
    record = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "filename": filename,
        "line_count": line_count,
        "elapsed": f"{elapsed:.2f}s",
        "result_file": result_file,
    }
    return [record] + list(history or [])[: MAX_HISTORY_ITEMS - 1]


def translate_text(
    text: str,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    history: list[dict] | None,
    model,
    tokenizer,
    device: str,
    max_src_len: int,
):
    text = (text or "").strip()
    if not text:
        return "", "Vui lòng nhập văn bản Hán/Nôm trước khi dịch.", history or [], render_text_history(history)

    try:
        start_time = time.perf_counter()
        pred = translate_single_text(text, num_beams, max_new_tokens, no_repeat_ngram_size, model, tokenizer, device, max_src_len)
        elapsed = time.perf_counter() - start_time
        next_history = add_text_history(history, text, pred, elapsed, num_beams, max_new_tokens, no_repeat_ngram_size)
        status = format_text_status(device, elapsed, len(text), num_beams, max_new_tokens, no_repeat_ngram_size)
        return pred, status, next_history, render_text_history(next_history)
    except Exception as exc:
        print(f"Lỗi dịch văn bản: {exc}")
        return "", "Không thể dịch văn bản lúc này. Vui lòng kiểm tra lại nội dung đầu vào.", history or [], render_text_history(history)


def get_uploaded_path(uploaded_file) -> Path | None:
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, (str, os.PathLike)):
        return Path(uploaded_file)
    file_path = getattr(uploaded_file, "name", None) or getattr(uploaded_file, "path", None)
    return Path(file_path) if file_path else None


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="latin-1", errors="ignore")


def read_csv_file(path: Path) -> str:
    last_error = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            lines = []
            with path.open("r", encoding=encoding, newline="") as file:
                reader = csv.reader(file)
                for row in reader:
                    cells = [cell.strip() for cell in row if cell and cell.strip()]
                    if cells:
                        lines.append(" ".join(cells))
            return "\n".join(lines)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    if last_error:
        raise last_error
    return ""


def read_uploaded_file(uploaded_file):
    path = get_uploaded_path(uploaded_file)
    if path is None:
        return "", "Vui lòng upload file .txt hoặc .csv trước."

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_FILE_EXTENSIONS:
        return "", "Định dạng chưa hỗ trợ. Vui lòng dùng file .txt hoặc .csv."

    try:
        content = read_text_file(path) if suffix == ".txt" else read_csv_file(path)
    except Exception as exc:
        print(f"Lỗi đọc file: {exc}")
        return "", "Không thể đọc file. Vui lòng kiểm tra lại nội dung hoặc encoding."

    if not content.strip():
        return "", "File không có nội dung để dịch."

    filename = path.name
    line_count = len([line for line in content.splitlines() if line.strip()])
    return content, f"Đã đọc file: {filename} | Số dòng/đoạn có nội dung: {line_count}"


def write_translation_file(source_name: str, translated_text: str) -> str:
    safe_stem = Path(source_name).stem or "translation"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(tempfile.gettempdir()) / f"{safe_stem}_quoc_ngu_{timestamp}.txt"
    output_path.write_text(translated_text, encoding="utf-8")
    return str(output_path)


def translate_file(
    uploaded_file,
    preview_text: str,
    num_beams: int,
    max_new_tokens: int,
    no_repeat_ngram_size: int,
    history: list[dict] | None,
    model,
    tokenizer,
    device: str,
    max_src_len: int,
):
    path = get_uploaded_path(uploaded_file)
    if path is None:
        return "", None, "Vui lòng upload file .txt hoặc .csv trước.", history or [], render_file_history(history)

    if path.suffix.lower() not in SUPPORTED_FILE_EXTENSIONS:
        return "", None, "Định dạng chưa hỗ trợ. Vui lòng dùng file .txt hoặc .csv.", history or [], render_file_history(history)

    text = (preview_text or "").strip()
    if not text:
        text, read_status = read_uploaded_file(uploaded_file)
        if not text.strip():
            return "", None, read_status, history or [], render_file_history(history)

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return "", None, "File không có nội dung để dịch.", history or [], render_file_history(history)

    start_time = time.perf_counter()
    translated_lines = []
    for line in lines:
        try:
            translated_lines.append(
                translate_single_text(line, num_beams, max_new_tokens, no_repeat_ngram_size, model, tokenizer, device, max_src_len)
            )
        except Exception as exc:
            print(f"Lỗi dịch dòng file: {exc}")
            translated_lines.append("[Lỗi dịch dòng này]")

    elapsed = time.perf_counter() - start_time
    translated_text = "\n".join(translated_lines)
    result_file = write_translation_file(path.name, translated_text)
    next_history = add_file_history(history, path.name, len(lines), elapsed, result_file)
    status = format_file_status(path.name, len(lines), elapsed, device, num_beams, max_new_tokens, no_repeat_ngram_size)
    return translated_text, result_file, status, next_history, render_file_history(next_history)


def clear_text_tab() -> tuple[str, str, str]:
    return "", "", "Đã xóa nội dung văn bản."


def clear_file_tab():
    return None, "", "", None, "Đã xóa file và kết quả."


def clear_text_history() -> tuple[list[dict], list[list[str]], str]:
    return [], [], "Đã xóa lịch sử dịch văn bản."


def clear_file_history() -> tuple[list[dict], list[list[str]], str]:
    return [], [], "Đã xóa lịch sử dịch file."


def advanced_options(prefix: str):
    gr.Markdown(
        """
        - `num_beams`: số hướng sinh được xét, cao hơn có thể ổn định hơn nhưng chậm hơn.
        - `max_new_tokens`: độ dài tối đa của kết quả.
        - `no_repeat_ngram_size`: hạn chế lặp cụm từ.
        """
    )
    beams = gr.Slider(1, 8, value=4, step=1, label=f"{prefix} num_beams")
    max_new = gr.Slider(16, 256, value=128, step=8, label=f"{prefix} max_new_tokens")
    no_repeat = gr.Slider(0, 6, value=3, step=1, label=f"{prefix} no_repeat_ngram_size")
    return beams, max_new, no_repeat


def build_app(model, tokenizer, device: str, max_src_len: int = 128):
    examples = [
        "天下太平",
        "政治家",
        "至是年六十一薨",
        "心胞絡羅𦟐䊷𫃚債𢙭",
        "吏税𠬠𠎪𠏲㗔𣃣𠫾𣃣𠺙每辺𠄼绳",
    ]

    copy_js = """
    async (text) => {
        if (!text || !text.trim()) {
            return "Chưa có kết quả để sao chép.";
        }
        await navigator.clipboard.writeText(text);
        return "Đã sao chép kết quả.";
    }
    """

    with gr.Blocks(title="Hán-Nôm → Quốc Ngữ Translator") as demo:
        text_history_state = gr.State([])
        file_history_state = gr.State([])

        gr.HTML(
            """
            <div class="app-header">
                <h1>Hán-Nôm → Quốc Ngữ Translator</h1>
                <p>Hệ thống hỗ trợ chuyển đổi văn bản Hán/Nôm sang Quốc ngữ bằng mô hình Transformer fine-tuned.</p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Dịch văn bản"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.Markdown("### Văn bản nguồn")
                        text_input = gr.Textbox(
                            label="Văn bản Hán/Nôm",
                            lines=10,
                            placeholder="Nhập hoặc dán văn bản Hán/Nôm cần chuyển đổi...",
                        )
                        with gr.Row():
                            text_translate_btn = gr.Button("Dịch văn bản", variant="primary")
                            text_clear_btn = gr.Button("Xóa nội dung")

                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.Markdown("### Kết quả")
                        text_output = gr.Textbox(label="Kết quả Quốc ngữ", lines=10, interactive=False)
                        text_copy_btn = gr.Button("Sao chép kết quả")
                        text_copy_status = gr.Textbox(label="Thông báo", interactive=False)

                text_status = gr.Textbox(label="Trạng thái xử lý", interactive=False)

                with gr.Accordion("Tùy chọn nâng cao", open=False):
                    text_beams, text_max_new, text_no_repeat = advanced_options("Văn bản")

                gr.Markdown("### Ví dụ mẫu")
                gr.Examples(examples=examples, inputs=text_input, label=None)

                with gr.Accordion("Lịch sử dịch văn bản", open=True):
                    text_history_table = gr.Dataframe(
                        headers=[
                            "Thời gian",
                            "Văn bản nguồn",
                            "Kết quả",
                            "Thời gian xử lý",
                            "num_beams",
                            "max_new_tokens",
                            "no_repeat_ngram_size",
                        ],
                        label=f"{MAX_HISTORY_ITEMS} bản ghi gần nhất trong phiên hiện tại",
                        interactive=False,
                        wrap=True,
                    )
                    text_clear_history_btn = gr.Button("Xóa lịch sử")

            with gr.Tab("Dịch file"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.Markdown("### File nguồn")
                        file_input = gr.File(label="Upload file .txt hoặc .csv", file_types=[".txt", ".csv"])
                        with gr.Row():
                            file_read_btn = gr.Button("Đọc file")
                            file_translate_btn = gr.Button("Dịch file", variant="primary")
                            file_clear_btn = gr.Button("Xóa file/kết quả")
                        file_preview = gr.Textbox(label="Preview nội dung file gốc", lines=12)

                    with gr.Column(scale=1, elem_classes=["panel"]):
                        gr.Markdown("### Kết quả dịch file")
                        file_output_text = gr.Textbox(label="Preview kết quả dịch", lines=12, interactive=False)
                        file_output = gr.File(label="Tải file kết quả .txt", interactive=False)

                file_status = gr.Textbox(label="Trạng thái xử lý file", interactive=False)

                with gr.Accordion("Tùy chọn nâng cao", open=False):
                    file_beams, file_max_new, file_no_repeat = advanced_options("File")

                with gr.Accordion("Lịch sử dịch file", open=True):
                    file_history_table = gr.Dataframe(
                        headers=["Thời gian", "Tên file", "Số dòng đã dịch", "Thời gian xử lý", "File kết quả"],
                        label=f"{MAX_HISTORY_ITEMS} bản ghi gần nhất trong phiên hiện tại",
                        interactive=False,
                        wrap=True,
                    )
                    file_clear_history_btn = gr.Button("Xóa lịch sử")

        text_translate_btn.click(
            fn=lambda: "Đang xử lý...",
            inputs=None,
            outputs=text_status,
        ).then(
            fn=lambda text, num_beams, max_new_tokens, no_repeat_ngram_size, history: translate_text(
                text,
                num_beams,
                max_new_tokens,
                no_repeat_ngram_size,
                history,
                model,
                tokenizer,
                device,
                max_src_len,
            ),
            inputs=[text_input, text_beams, text_max_new, text_no_repeat, text_history_state],
            outputs=[text_output, text_status, text_history_state, text_history_table],
        )
        text_clear_btn.click(clear_text_tab, outputs=[text_input, text_output, text_status])
        text_copy_btn.click(
            lambda text: "Đã sao chép kết quả." if (text or "").strip() else "Chưa có kết quả để sao chép.",
            inputs=text_output,
            outputs=text_copy_status,
            js=copy_js,
        )
        text_clear_history_btn.click(clear_text_history, outputs=[text_history_state, text_history_table, text_status])

        file_read_btn.click(read_uploaded_file, inputs=file_input, outputs=[file_preview, file_status])
        file_translate_btn.click(
            fn=lambda: "Đang xử lý file...",
            inputs=None,
            outputs=file_status,
        ).then(
            fn=lambda uploaded_file, preview_text, num_beams, max_new_tokens, no_repeat_ngram_size, history: translate_file(
                uploaded_file,
                preview_text,
                num_beams,
                max_new_tokens,
                no_repeat_ngram_size,
                history,
                model,
                tokenizer,
                device,
                max_src_len,
            ),
            inputs=[file_input, file_preview, file_beams, file_max_new, file_no_repeat, file_history_state],
            outputs=[file_output_text, file_output, file_status, file_history_state, file_history_table],
        )
        file_clear_btn.click(clear_file_tab, outputs=[file_input, file_preview, file_output_text, file_output, file_status])
        file_clear_history_btn.click(clear_file_history, outputs=[file_history_state, file_history_table, file_status])

    return demo


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="model_output/best_model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    model, tokenizer, device = load_model(args.model_dir)
    demo = build_app(model, tokenizer, device)
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
