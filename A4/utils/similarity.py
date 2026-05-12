from typing import Any

import numpy as np


def cosine_similarity(vec1: Any, vec2: Any) -> float:
    """通用余弦相似度函数，支持 list、numpy array 和 torch tensor。"""
    arr1 = np.asarray(vec1, dtype=np.float32)
    arr2 = np.asarray(vec2, dtype=np.float32)

    denominator = np.linalg.norm(arr1) * np.linalg.norm(arr2)
    if denominator == 0:
        return 0.0

    return float(np.dot(arr1, arr2) / denominator)


def describe_similarity(score: float) -> str:
    """把数值相似度转成教学展示用的中文解释。"""
    if score >= 0.85:
        return "两个上下文中的目标词语义非常接近。"
    if score >= 0.65:
        return "两个上下文中的目标词存在一定语义关联。"
    if score >= 0.45:
        return "两个上下文中的目标词语义相似度中等，可能存在词义变化。"
    return "两个上下文中的目标词语义差异较明显。"
