import re
from functools import lru_cache
from typing import Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "bert-base-uncased"


@lru_cache(maxsize=1)
def load_bert_model() -> Tuple[object, object, torch.device]:
    """加载并缓存 BERT tokenizer 和模型。

    transformers 的 from_pretrained 会自动使用本地缓存；如果本地没有模型，
    会自动下载 bert-base-uncased。lru_cache 可以避免 Streamlit 每次刷新页面
    都重新加载模型，保证课堂演示更流畅。
    """
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModel.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def _find_target_span(sentence: str, target_word: str) -> Tuple[int, int]:
    """找到目标词在句子中的字符位置，优先匹配完整单词。"""
    clean_target = target_word.strip()
    if not clean_target:
        raise ValueError("目标词不能为空。")

    pattern = re.compile(rf"\b{re.escape(clean_target)}\b", flags=re.IGNORECASE)
    match = pattern.search(sentence)

    if match is None:
        # 如果完整单词没有命中，再尝试宽松匹配，方便处理简单变体或标点。
        match = re.search(re.escape(clean_target), sentence, flags=re.IGNORECASE)

    if match is None:
        raise ValueError(f"句子中没有找到目标词：{target_word}")

    return match.start(), match.end()


def get_word_embedding(sentence: str, target_word: str) -> torch.Tensor:
    """提取目标词在给定句子中的 BERT 上下文向量。

    BERT 可能把一个词切成多个 WordPiece 子词，例如 "aircrafts" 可能被拆分。
    因此这里根据 tokenizer 的 offset_mapping 找到与目标词字符区间重叠的
    token，并对这些 token 的 hidden states 求平均。
    """
    tokenizer, model, device = load_bert_model()
    target_start, target_end = _find_target_span(sentence, target_word)

    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=128,
    )
    offset_mapping = encoded.pop("offset_mapping")[0].tolist()
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        hidden_states = outputs.last_hidden_state[0]

    token_indices = []
    for index, (token_start, token_end) in enumerate(offset_mapping):
        # [CLS]、[SEP] 等特殊 token 的 offset 通常是 (0, 0)，需要排除。
        if token_start == token_end:
            continue
        overlaps_target = token_start < target_end and token_end > target_start
        if overlaps_target:
            token_indices.append(index)

    if not token_indices:
        raise ValueError(f"BERT tokenizer 未能定位目标词：{target_word}")

    embedding = hidden_states[token_indices].mean(dim=0)
    return embedding.detach().cpu()


def compute_similarity(vec1: torch.Tensor, vec2: torch.Tensor) -> float:
    """计算两个上下文向量的余弦相似度。"""
    score = F.cosine_similarity(vec1.unsqueeze(0), vec2.unsqueeze(0)).item()
    return float(score)
