"""Word2Vec 训练与相似词查询模块。"""

from __future__ import annotations

from typing import Iterable, List, Tuple


def _patch_scipy_for_gensim() -> None:
    """兼容部分 SciPy 版本移除 scipy.linalg.triu 的问题。"""
    try:
        import numpy as np
        import scipy.linalg

        if not hasattr(scipy.linalg, "triu"):
            scipy.linalg.triu = np.triu
        if not hasattr(scipy.linalg, "tril"):
            scipy.linalg.tril = np.tril
    except Exception:
        # 如果 SciPy 本身不可用，后续 gensim 会给出明确安装错误。
        pass


def _clean_sentences(sentences: Iterable[Iterable[str]]) -> List[List[str]]:
    """过滤空句子，避免 gensim 训练时报错。"""
    return [[token.lower() for token in sentence if token] for sentence in sentences if sentence]


def train_word2vec(
    sentences: Iterable[Iterable[str]],
    sg: int = 0,
    window: int = 5,
    vector_size: int = 100,
):
    """训练 Word2Vec 模型。

    sg=0 表示 CBOW，sg=1 表示 Skip-Gram。
    """
    _patch_scipy_for_gensim()
    from gensim.models import Word2Vec

    cleaned_sentences = _clean_sentences(sentences)
    if not cleaned_sentences:
        raise ValueError("训练语料为空，无法训练 Word2Vec。")

    model = Word2Vec(
        sentences=cleaned_sentences,
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=1,
        sg=sg,
        seed=42,
        epochs=80,
    )
    return model


def get_similar_words(model, word: str, topn: int = 5) -> List[Tuple[str, float]]:
    """查询 Word2Vec 最相似词。"""
    normalized_word = word.strip().lower()
    return [
        (item_word, float(score))
        for item_word, score in model.wv.most_similar(normalized_word, topn=topn)
    ]

