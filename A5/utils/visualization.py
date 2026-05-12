"""Streamlit 页面 HTML 可视化辅助函数。"""

from __future__ import annotations

import html
import re
from typing import Dict, Iterable, List


DISCOURSE_COLORS = {
    "Temporal": "#bfdbfe",
    "Contingency": "#fde68a",
    "Comparison": "#fecaca",
    "Expansion": "#bbf7d0",
}


def _highlight_boundary_token(text: str, boundary_token: str = "") -> str:
    """高亮 EDU 边界 token，默认高亮最后一个非空 token。"""

    if not text:
        return ""

    token = boundary_token.strip() if boundary_token else ""
    if token:
        position = text.lower().rfind(token.lower())
        if position >= 0:
            before = html.escape(text[:position])
            marked = html.escape(text[position : position + len(token)])
            after = html.escape(text[position + len(token) :])
            return f"{before}<span class='boundary-token'>{marked}</span>{after}"

    match = re.search(r"(\S+)(\s*)$", text)
    if not match:
        return html.escape(text)

    before = html.escape(text[: match.start(1)])
    marked = html.escape(match.group(1))
    after = html.escape(match.group(2))
    return f"{before}<span class='boundary-token'>{marked}</span>{after}"


def render_edu_cards(edus: Iterable[Dict[str, object] | str], title: str) -> str:
    """渲染 EDU 卡片列表。"""

    cards: List[str] = [f"<div class='edu-list-title'>{html.escape(title)}</div>"]
    for index, item in enumerate(edus, start=1):
        if isinstance(item, dict):
            text = str(item.get("text", ""))
            boundary = str(item.get("boundary_token", ""))
        else:
            text = str(item)
            boundary = ""
        body = _highlight_boundary_token(text, boundary)
        cards.append(
            "<div class='edu-card'>"
            f"<div class='edu-index'>EDU {index}</div>"
            f"<div class='edu-text'>{body}</div>"
            "</div>"
        )
    return "<div class='edu-list'>" + "".join(cards) + "</div>"


def render_discourse_highlight(text: str, connectives: List[Dict[str, object]]) -> str:
    """在原句中高亮显式连接词，并标注 PDTB 类别。"""

    pieces: List[str] = []
    cursor = 0
    for item in sorted(connectives, key=lambda value: int(value["start"])):
        start = int(item["start"])
        end = int(item["end"])
        if start < cursor:
            continue
        category = str(item["category"])
        label = str(item["label"])
        color = DISCOURSE_COLORS.get(category, "#e5e7eb")
        pieces.append(html.escape(text[cursor:start]))
        pieces.append(
            f"<span class='connective-chip' style='background:{color};'>"
            f"<strong>{html.escape(text[start:end])}</strong> [{html.escape(label)}]"
            "</span>"
        )
        cursor = end
    pieces.append(html.escape(text[cursor:]))
    return "<div class='highlight-box'>" + "".join(pieces) + "</div>"


def render_argument_card(title: str, text: str, color: str) -> str:
    """渲染 Arg1 / Arg2 色块。"""

    safe_text = html.escape(text) if text else "未抽取到内容"
    return (
        f"<div class='argument-card' style='background:{color};'>"
        f"<div class='argument-title'>{html.escape(title)}</div>"
        f"<div class='argument-text'>{safe_text}</div>"
        "</div>"
    )


def render_cluster_summary(clusters: List[List[Dict[str, object]]]) -> str:
    """生成结构化 cluster 输出。"""

    if not clusters:
        return "未发现可展示的 Coreference Cluster。"

    lines: List[str] = []
    for index, cluster in enumerate(clusters, start=1):
        mentions = [str(mention.get("text", "")) for mention in cluster if mention.get("text")]
        lines.append(f"Cluster {index}: {mentions}")
    return "\n".join(lines)
