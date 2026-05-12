from __future__ import annotations

import warnings

import nltk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu


_NLTK_RESOURCES_READY = False


def ensure_nltk_resources() -> None:
    """按需下载常见 NLTK 资源；BLEU 字符切分本身不依赖分词模型。"""
    global _NLTK_RESOURCES_READY
    if _NLTK_RESOURCES_READY:
        return

    optional_resources = (
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    )
    for package_name, resource_path in optional_resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass

    _NLTK_RESOURCES_READY = True


def _char_tokenize(text: str) -> list[str]:
    return [char for char in text.strip() if not char.isspace()]


def calculate_bleu(reference: str, candidate: str) -> float:
    """使用中文字符切分和 sentence_bleu 计算 BLEU 分数，返回 0 到 1 的浮点数。"""
    ensure_nltk_resources()

    reference_tokens = _char_tokenize(reference)
    candidate_tokens = _char_tokenize(candidate)
    if not reference_tokens or not candidate_tokens:
        return 0.0

    smoothing_function = SmoothingFunction().method1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        score = sentence_bleu(
            [reference_tokens],
            candidate_tokens,
            smoothing_function=smoothing_function,
        )

    return float(score)
