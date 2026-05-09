"""Gradio demo app cho mô hình Hán-Nôm -> Hán-Việt."""

from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_model(model_dir: str):
    if not Path(model_dir).exists():
        raise FileNotFoundError(f"Không thấy model_dir={model_dir}. Hãy train trước hoặc trỏ đúng thư mục best_model.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(device).eval()
    return model, tokenizer, device


def build_app(model, tokenizer, device: str, max_src_len: int = 128):
    def translate(text: str, num_beams: int, max_new_tokens: int, no_repeat_ngram_size: int):
        text = (text or "").strip()
        if not text:
            return "", "Nhập văn bản Hán/Nôm để dịch."
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_src_len).to(device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                num_beams=int(num_beams),
                max_new_tokens=int(max_new_tokens),
                no_repeat_ngram_size=int(no_repeat_ngram_size),
                early_stopping=True,
            )
        pred = tokenizer.decode(out[0], skip_special_tokens=True)
        return pred, f"Device: {device.upper()} | beams={num_beams}"

    examples = [
        "天下太平",
        "政治家",
        "至是年六十一薨",
        "心胞絡羅𦟐䊷𫃚債𢙭",
        "吏税𠬠𠎪𠏲㗔𣃣𠫾𣃣𠺙每边𠄼绳",
    ]

    with gr.Blocks(title="Hán-Nôm → Hán-Việt Translator") as demo:
        gr.Markdown("# Hán-Nôm → Hán-Việt Translator\nDemo dịch máy dùng Transformer fine-tuned.")
        with gr.Row():
            src = gr.Textbox(label="Văn bản Hán/Nôm", lines=5, placeholder="Nhập chữ Hán/Nôm...")
            with gr.Column():
                out = gr.Textbox(label="Phiên âm Hán-Việt", lines=5)
                status = gr.Textbox(label="Trạng thái", interactive=False)
        with gr.Accordion("Tùy chọn sinh", open=False):
            beams = gr.Slider(1, 8, value=4, step=1, label="num_beams")
            max_new = gr.Slider(16, 256, value=128, step=8, label="max_new_tokens")
            no_repeat = gr.Slider(0, 6, value=3, step=1, label="no_repeat_ngram_size")
        btn = gr.Button("Dịch", variant="primary")
        btn.click(translate, inputs=[src, beams, max_new, no_repeat], outputs=[out, status])
        gr.Examples(examples=examples, inputs=src)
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
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
