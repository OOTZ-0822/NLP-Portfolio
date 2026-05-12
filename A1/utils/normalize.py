"""中文文本规范化工具。"""

from __future__ import annotations

import re
import unicodedata

from opencc import OpenCC


_CONVERTER = OpenCC("t2s")


def full_width_to_half(text: str) -> str:
    """将全角字符转换为半角字符。"""
    result = []
    for char in text:
        code = ord(char)
        if code == 0x3000:
            result.append(" ")
        elif 0xFF01 <= code <= 0xFF5E:
            result.append(chr(code - 0xFEE0))
        else:
            result.append(char)
    return "".join(result)


def normalize_text(text: str) -> str:
    """规范化中文文本，降低后续 NLP 处理中的噪声。"""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = full_width_to_half(normalized)
    normalized = _CONVERTER.convert(normalized)
    normalized = normalized.lower()

    # 仅保留中文、英文、数字与空白，其他符号统一视作分隔噪声。
    normalized = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized
