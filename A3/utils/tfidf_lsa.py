"""TF-IDF 与 LSA 计算模块。"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_tfidf(docs: List[str]) -> Tuple[object, TfidfVectorizer, pd.DataFrame]:
    """计算 TF-IDF 矩阵。

    返回：
    - scipy sparse matrix
    - 已拟合的 TfidfVectorizer
    - 便于 Streamlit 展示的 DataFrame
    """
    vectorizer = TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-']+\b",
        max_features=80,
    )
    tfidf_matrix = vectorizer.fit_transform(docs)
    feature_names = vectorizer.get_feature_names_out()
    matrix_df = pd.DataFrame(
        tfidf_matrix.toarray(),
        columns=feature_names,
        index=[f"句子{i + 1}" for i in range(len(docs))],
    )
    return tfidf_matrix, vectorizer, matrix_df


def extract_keywords(
    tfidf_matrix,
    feature_names=None,
    top_n: int = 5,
) -> pd.DataFrame:
    """从平均 TF-IDF 权重中提取 TopN 关键词。

    为了兼容题目中的函数名要求，feature_names 允许为空；
    页面中会传入 vectorizer.get_feature_names_out() 以显示真实单词。
    """
    if feature_names is None:
        feature_names = [f"term_{i + 1}" for i in range(tfidf_matrix.shape[1])]

    mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    top_indices = mean_scores.argsort()[::-1][:top_n]
    return pd.DataFrame(
        {
            "关键词": [feature_names[index] for index in top_indices],
            "平均TF-IDF": [round(float(mean_scores[index]), 4) for index in top_indices],
        }
    )


def compute_lsa_coordinates(
    tfidf_matrix,
    feature_names,
    max_words: int = 40,
) -> pd.DataFrame:
    """使用 TruncatedSVD 将词向量降到二维，返回 Plotly 可用的数据。

    这里把 TF-IDF 矩阵转置为“词 x 文档”的矩阵，再做 SVD，
    因而每个点代表一个词在潜在语义空间中的位置。
    """
    word_doc_matrix = tfidf_matrix.T
    weights = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    keep_indices = weights.argsort()[::-1][:max_words]

    if len(keep_indices) == 0:
        return pd.DataFrame(columns=["词", "维度1", "维度2", "平均TF-IDF"])

    selected_matrix = word_doc_matrix[keep_indices]
    selected_words = [feature_names[index] for index in keep_indices]
    selected_weights = weights[keep_indices]

    # TruncatedSVD 至少需要两个方向；短文本不足时使用稳定的展示 fallback。
    if min(selected_matrix.shape) < 2:
        coordinates = np.column_stack(
            [
                np.arange(len(selected_words), dtype=float),
                selected_weights,
            ]
        )
    else:
        svd = TruncatedSVD(n_components=2, random_state=42)
        coordinates = svd.fit_transform(selected_matrix)

    return pd.DataFrame(
        {
            "词": selected_words,
            "维度1": coordinates[:, 0],
            "维度2": coordinates[:, 1],
            "平均TF-IDF": selected_weights,
        }
    )


def summarize_documents(docs: List[str]) -> Dict[str, int]:
    """返回简单语料统计。"""
    token_count = sum(len(doc.split()) for doc in docs)
    return {"句子数": len(docs), "粗略词数": token_count}

