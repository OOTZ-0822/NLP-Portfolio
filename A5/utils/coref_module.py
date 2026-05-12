"""fastcoref 指代消解封装。

优先使用 fastcoref；如果模型下载或加载失败，则自动启用规则 fallback，
保证 Streamlit 页面不会因为外部模型不可用而崩溃。
"""

from __future__ import annotations

import html
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple


CLUSTER_COLORS = [
    "#bae6fd",
    "#bbf7d0",
    "#fde68a",
    "#fecdd3",
    "#ddd6fe",
    "#fed7aa",
]


@lru_cache(maxsize=1)
def _load_fastcoref_model():
    """懒加载 fastcoref 模型。

    fastcoref 底层依赖 transformers 和 torch，首次运行会从 Hugging Face
    下载模型权重。这里把加载放到函数内部，避免应用启动时长时间阻塞。
    """

    import transformers  # noqa: F401 - 显式检查 transformers 依赖是否可用
    from fastcoref import FCoref

    return FCoref(device="cpu")


def _span_from_string(text: str, mention: str, used_spans: set[Tuple[int, int]]) -> Optional[Dict[str, Any]]:
    """为字符串 mention 寻找一个尚未使用的文本位置。"""

    pattern = re.compile(re.escape(mention), flags=re.IGNORECASE)
    for match in pattern.finditer(text):
        span = (match.start(), match.end())
        if span not in used_spans:
            used_spans.add(span)
            return {"text": text[span[0] : span[1]], "start": span[0], "end": span[1]}
    return {"text": mention, "start": None, "end": None}


def _normalize_mention(text: str, mention: Any, used_spans: set[Tuple[int, int]]) -> Optional[Dict[str, Any]]:
    """兼容 fastcoref 可能返回的 span tuple、dict 或字符串格式。"""

    if isinstance(mention, dict):
        start = mention.get("start")
        end = mention.get("end")
        mention_text = mention.get("text")
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            used_spans.add((start, end))
            return {"text": text[start:end], "start": start, "end": end}
        if isinstance(mention_text, str):
            return _span_from_string(text, mention_text, used_spans)

    if isinstance(mention, (tuple, list)) and len(mention) >= 2:
        start, end = mention[0], mention[1]
        if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
            used_spans.add((start, end))
            return {"text": text[start:end], "start": start, "end": end}

    if isinstance(mention, str):
        return _span_from_string(text, mention, used_spans)

    return None


def _normalize_clusters(text: str, raw_clusters: Any) -> List[List[Dict[str, Any]]]:
    """将模型输出统一成 list[list[{text,start,end}]]。"""

    normalized: List[List[Dict[str, Any]]] = []
    used_spans: set[Tuple[int, int]] = set()

    for cluster in raw_clusters or []:
        cluster_mentions: List[Dict[str, Any]] = []
        for mention in cluster:
            item = _normalize_mention(text, mention, used_spans)
            if item and item.get("text"):
                cluster_mentions.append(item)
        if len(cluster_mentions) >= 2:
            normalized.append(cluster_mentions)

    return normalized


def _rule_based_coref(text: str, error: str = "") -> Dict[str, Any]:
    """轻量 fallback：找首个专名实体，并连接后续英文代词。

    它不是完整指代消解模型，只用于网络或模型不可用时维持教学演示。
    """

    clusters: List[List[Dict[str, Any]]] = []
    entity_match = re.search(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text)

    if entity_match:
        mentions = [
            {
                "text": entity_match.group(0),
                "start": entity_match.start(),
                "end": entity_match.end(),
            }
        ]
        pronoun_pattern = re.compile(r"\b(he|him|his|she|her|hers|they|them|their|it|its)\b", re.IGNORECASE)
        for match in pronoun_pattern.finditer(text, pos=entity_match.end()):
            mentions.append({"text": match.group(0), "start": match.start(), "end": match.end()})
        if len(mentions) >= 2:
            clusters.append(mentions)

    return {
        "clusters": clusters,
        "engine": "规则 fallback",
        "used_fallback": True,
        "error": error,
    }


def resolve_coreference(text: str, use_fastcoref: bool = True) -> Dict[str, Any]:
    """执行指代消解并返回标准化 clusters。"""

    clean_text = text.strip()
    if not clean_text:
        return {"clusters": [], "engine": "无输入", "used_fallback": True, "error": ""}

    if not use_fastcoref:
        return _rule_based_coref(clean_text)

    try:
        model = _load_fastcoref_model()
        try:
            predictions = model.predict(texts=[clean_text])
        except TypeError:
            predictions = model.predict([clean_text])

        prediction = predictions[0]
        try:
            raw_clusters = prediction.get_clusters(as_strings=False)
        except TypeError:
            raw_clusters = prediction.get_clusters()

        clusters = _normalize_clusters(clean_text, raw_clusters)
        if not clusters:
            # 有些版本默认返回字符串 mention，再尝试一次并用字符串定位。
            raw_clusters = prediction.get_clusters()
            clusters = _normalize_clusters(clean_text, raw_clusters)

        return {
            "clusters": clusters,
            "engine": "fastcoref",
            "used_fallback": False,
            "error": "",
        }
    except Exception as exc:
        return _rule_based_coref(clean_text, error=str(exc))


def highlight_clusters(text: str, clusters: List[List[Dict[str, Any]]]) -> str:
    """将同一 cluster 的 mention 用相同背景色高亮。"""

    spans: List[Tuple[int, int, int, str]] = []
    for cluster_index, cluster in enumerate(clusters):
        for mention in cluster:
            start = mention.get("start")
            end = mention.get("end")
            if isinstance(start, int) and isinstance(end, int) and 0 <= start < end <= len(text):
                spans.append((start, end, cluster_index, mention.get("text", text[start:end])))

    spans.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: List[Tuple[int, int, int, str]] = []
    occupied: List[Tuple[int, int]] = []
    for start, end, cluster_index, mention_text in spans:
        if any(start < used_end and end > used_start for used_start, used_end in occupied):
            continue
        accepted.append((start, end, cluster_index, mention_text))
        occupied.append((start, end))

    pieces: List[str] = []
    cursor = 0
    for start, end, cluster_index, _ in sorted(accepted, key=lambda item: item[0]):
        pieces.append(html.escape(text[cursor:start]))
        color = CLUSTER_COLORS[cluster_index % len(CLUSTER_COLORS)]
        pieces.append(
            f"<span class='coref-mention' style='background:{color};'>"
            f"{html.escape(text[start:end])}</span>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))

    return "<div class='highlight-box'>" + "".join(pieces) + "</div>"
