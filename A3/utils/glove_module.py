"""GloVe 加载、词类比和词相似度模块。"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Tuple

from utils.word2vec_module import _patch_scipy_for_gensim


GLOVE_MODEL_NAME = "glove-twitter-25"


@lru_cache(maxsize=1)
def load_glove_model():
    """使用 gensim.downloader 加载并缓存 glove-twitter-25。

    gensim 会自动把模型缓存到本机 gensim-data 目录，后续运行不会重复下载。
    """
    _patch_scipy_for_gensim()
    import gensim.downloader as api

    return api.load(GLOVE_MODEL_NAME)


def analogy(model, a: str, b: str, c: str, topn: int = 5) -> List[Tuple[str, float]]:
    """计算 vector(A) - vector(B) + vector(C) 的近邻词。"""
    return [
        (word, float(score))
        for word, score in model.most_similar(
            positive=[a.lower().strip(), c.lower().strip()],
            negative=[b.lower().strip()],
            topn=topn,
        )
    ]


def cosine_similarity(model, word1: str, word2: str) -> float:
    """计算两个词的余弦相似度。"""
    return float(model.similarity(word1.lower().strip(), word2.lower().strip()))

