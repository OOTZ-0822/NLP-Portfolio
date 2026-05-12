"""GPT-2 perplexity 评估模块。"""

import math
import re
from typing import List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def load_gpt2_perplexity_model() -> Tuple[GPT2TokenizerFast, GPT2LMHeadModel]:
    """加载 GPT-2 tokenizer 和 GPT2LMHeadModel。"""
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()
    return tokenizer, model


def split_english_sentences(text: str) -> List[str]:
    """将输入英文文本按句号、问号、感叹号简单切分为句子列表。"""
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text.strip())]
    return [sentence for sentence in sentences if sentence]


def calculate_sentence_perplexity(
    sentence: str,
    tokenizer: GPT2TokenizerFast,
    model: GPT2LMHeadModel,
) -> Tuple[float, float]:
    """计算单个句子的 CrossEntropyLoss 和 perplexity。"""
    encoded = tokenizer(sentence, return_tensors="pt")
    input_ids = encoded["input_ids"]

    if input_ids.shape[1] < 2:
        return 0.0, 1.0

    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()

        loss_function = nn.CrossEntropyLoss()
        loss = loss_function(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

    loss_value = float(loss.item())
    perplexity = float(math.exp(loss_value))
    return loss_value, perplexity


def evaluate_perplexity(
    text: str,
    tokenizer: GPT2TokenizerFast,
    model: GPT2LMHeadModel,
) -> pd.DataFrame:
    """计算多句英文文本中每个句子的 loss 和 perplexity。"""
    rows = []
    sentences = split_english_sentences(text)

    for sentence in sentences:
        loss, perplexity = calculate_sentence_perplexity(sentence, tokenizer, model)
        rows.append(
            {
                "sentence": sentence,
                "loss": loss,
                "perplexity": perplexity,
            }
        )

    return pd.DataFrame(rows)


def create_perplexity_bar_chart(perplexity_df: pd.DataFrame):
    """使用 matplotlib 绘制每个句子的 perplexity 柱状图。"""
    labels = [f"S{i + 1}" for i in range(len(perplexity_df))]
    values = perplexity_df["perplexity"].tolist()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#E45756")
    ax.set_title("GPT-2 Sentence Perplexity")
    ax.set_xlabel("Sentence")
    ax.set_ylabel("Perplexity")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig
