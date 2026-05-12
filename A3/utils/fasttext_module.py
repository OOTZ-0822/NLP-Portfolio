"""FastText 与简化 Sent2Vec 模块。"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from utils.preprocessing import tokenize_text
from utils.word2vec_module import _patch_scipy_for_gensim, _clean_sentences


def train_fasttext(
    sentences: Iterable[Iterable[str]],
    vector_size: int = 100,
    window: int = 5,
):
    """训练 FastText 模型。"""
    _patch_scipy_for_gensim()
    from gensim.models import FastText

    cleaned_sentences = _clean_sentences(sentences)
    if not cleaned_sentences:
        raise ValueError("训练语料为空，无法训练 FastText。")

    model = FastText(
        sentences=cleaned_sentences,
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=1,
        sg=1,
        seed=42,
        epochs=80,
        min_n=3,
        max_n=6,
    )
    return model


def get_fasttext_similar_words(model, word: str, topn: int = 5) -> List[Tuple[str, float]]:
    """查询 FastText 最相似词，支持一定程度的 OOV 输入。"""
    normalized_word = word.strip().lower()
    return [
        (item_word, float(score))
        for item_word, score in model.wv.most_similar(normalized_word, topn=topn)
    ]


def sentence_vector(model, sentence: str) -> np.ndarray:
    """用 Average Pooling 构造句向量。"""
    tokens = tokenize_text(sentence, remove_stopwords=True)
    if not tokens:
        return np.zeros(model.vector_size, dtype=float)
    vectors = [model.wv[token] for token in tokens]
    return np.mean(vectors, axis=0)


def sentence_similarity(model, sentence1: str, sentence2: str) -> float:
    """计算两个句向量的余弦相似度。"""
    vec1 = sentence_vector(model, sentence1)
    vec2 = sentence_vector(model, sentence2)
    denominator = np.linalg.norm(vec1) * np.linalg.norm(vec2)
    if denominator == 0:
        return 0.0
    return float(np.dot(vec1, vec2) / denominator)
