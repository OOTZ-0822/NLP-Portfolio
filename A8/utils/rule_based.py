from __future__ import annotations


WORD_DICT = {
    "a": "一个",
    "an": "一个",
    "and": "和",
    "apple": "苹果",
    "are": "是",
    "at": "在",
    "bad": "坏的",
    "book": "书",
    "cat": "猫",
    "cats": "猫",
    "coffee": "咖啡",
    "computer": "计算机",
    "dog": "狗",
    "dogs": "狗",
    "drink": "喝",
    "eat": "吃",
    "fast": "快的",
    "from": "从",
    "good": "好的",
    "happy": "高兴的",
    "he": "他",
    "i": "我",
    "in": "在",
    "is": "是",
    "it": "它",
    "language": "语言",
    "like": "喜欢",
    "likes": "喜欢",
    "love": "爱",
    "machine": "机器",
    "on": "在",
    "rains": "下雨",
    "sad": "伤心的",
    "she": "她",
    "slow": "慢的",
    "student": "学生",
    "tea": "茶",
    "teacher": "老师",
    "that": "那个",
    "the": "这个",
    "they": "他们",
    "this": "这个",
    "to": "到",
    "today": "今天",
    "tomorrow": "明天",
    "translation": "翻译",
    "very": "非常",
    "water": "水",
    "we": "我们",
    "weather": "天气",
    "with": "和",
    "you": "你",
}

PUNCTUATION_MAP = {
    ".": "。",
    ",": "，",
    "?": "？",
    "!": "！",
    ";": "；",
    ":": "：",
}


def _translate_token(token: str) -> str:
    trailing_marks = ""
    core = token

    while core and core[-1] in PUNCTUATION_MAP:
        trailing_marks = PUNCTUATION_MAP[core[-1]] + trailing_marks
        core = core[:-1]

    translated = WORD_DICT.get(core.lower(), core)
    return f"{translated}{trailing_marks}"


def rule_based_translate(text: str) -> str:
    """基于空格 split 的逐词直译，未命中的单词保留原文。"""
    tokens = text.strip().split()
    if not tokens:
        return ""

    return " ".join(_translate_token(token) for token in tokens)
