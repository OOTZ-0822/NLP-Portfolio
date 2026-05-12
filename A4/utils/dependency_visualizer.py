from spacy import displacy

from utils.srl_module import load_spacy_model


def render_dependency_graph(text: str) -> str:
    """使用 spaCy displaCy 渲染依存关系图，返回可嵌入 Streamlit 的 HTML。"""
    nlp = load_spacy_model()
    doc = nlp(text)

    options = {
        "compact": True,
        "distance": 112,
        "arrow_stroke": 2,
        "arrow_width": 8,
        "bg": "transparent",
        "color": "#dbeafe",
        "font": "Arial",
    }

    graph = displacy.render(doc, style="dep", options=options, page=False)

    # 外层容器只负责提供滚动和背景，避免长句子在窄屏中挤压页面。
    return f"""
    <div style="
        width: 100%;
        min-height: 330px;
        overflow-x: auto;
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 8px;
        padding: 18px;
        background: rgba(15, 23, 42, 0.88);
    ">
        {graph}
    </div>
    """
