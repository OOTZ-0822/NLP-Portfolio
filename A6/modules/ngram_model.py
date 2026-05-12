"""n-gram 语言模型模块。"""

from collections import Counter
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import nltk
import pandas as pd


def tokenize_text(text: str) -> List[str]:
    """使用 nltk 对文本进行简单分词，并统一转换为小写 token。"""
    raw_tokens = nltk.tokenize.wordpunct_tokenize(text.lower())
    tokens = [token for token in raw_tokens if any(char.isalnum() for char in token)]
    return tokens


def add_start_tokens(tokens: List[str], n: int) -> List[str]:
    """为 bigram 和 trigram 添加句首标记，方便计算开头位置的概率。"""
    if n <= 1:
        return tokens
    return ["<s>"] * (n - 1) + tokens


def build_ngram_counts(tokens: List[str], n: int) -> Counter:
    """根据 token 列表和 n 值统计 n-gram 频率。"""
    padded_tokens = add_start_tokens(tokens, n)
    ngram_list = list(nltk.ngrams(padded_tokens, n))
    return Counter(ngram_list)


def build_context_counts(tokens: List[str], n: int) -> Counter:
    """统计 n-gram 的上下文频率，unigram 使用总 token 数作为上下文。"""
    if n == 1:
        return Counter({(): len(tokens)})

    padded_tokens = add_start_tokens(tokens, n)
    context_list = list(nltk.ngrams(padded_tokens, n - 1))
    return Counter(context_list)


def get_ngram_frequency_dataframe(ngram_counts: Counter) -> pd.DataFrame:
    """将 n-gram 频率 Counter 转换为可展示的 DataFrame。"""
    rows = [
        {"ngram": " ".join(ngram), "count": count}
        for ngram, count in ngram_counts.most_common()
    ]
    return pd.DataFrame(rows)


def calculate_joint_probability(
    train_tokens: List[str],
    test_tokens: List[str],
    n: int,
    add_one_smoothing: bool,
) -> Tuple[pd.DataFrame, float, Dict[Tuple[str, ...], int]]:
    """计算测试句子的 n-gram 联合概率，并返回每一步概率明细。"""
    ngram_counts = build_ngram_counts(train_tokens, n)
    context_counts = build_context_counts(train_tokens, n)
    vocabulary = set(train_tokens)
    vocabulary_size = len(vocabulary)
    total_tokens = len(train_tokens)

    padded_test_tokens = add_start_tokens(test_tokens, n)
    test_ngrams = list(nltk.ngrams(padded_test_tokens, n))

    rows = []
    joint_probability = 1.0

    for ngram in test_ngrams:
        if n == 1:
            context = ()
            denominator_count = total_tokens
        else:
            context = ngram[:-1]
            denominator_count = context_counts[context]

        count = ngram_counts[ngram]

        if add_one_smoothing:
            denominator = denominator_count + vocabulary_size
            probability = (count + 1) / denominator if denominator > 0 else 0.0
            formula = f"({count}+1)/({denominator_count}+{vocabulary_size})"
        else:
            denominator = denominator_count
            probability = count / denominator if denominator > 0 else 0.0
            formula = f"{count}/{denominator_count}"

        joint_probability *= probability

        rows.append(
            {
                "ngram": " ".join(ngram),
                "context": " ".join(context) if context else "(empty)",
                "count": count,
                "context_count": denominator_count,
                "probability": probability,
                "formula": formula,
            }
        )

    return pd.DataFrame(rows), joint_probability, dict(ngram_counts)


def create_top_ngram_chart(ngram_counts: Counter, top_k: int = 10):
    """使用 matplotlib 绘制出现频率最高的 n-gram 柱状图。"""
    top_items = ngram_counts.most_common(top_k)
    labels = [" ".join(ngram) for ngram, _ in top_items]
    values = [count for _, count in top_items]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#4C78A8")
    ax.set_title(f"Top {top_k} n-gram Frequency")
    ax.set_xlabel("n-gram")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig
