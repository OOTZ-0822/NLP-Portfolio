"""可视化辅助函数。"""

from html import escape
from typing import Optional


def wrap_svg(svg: str, min_width: int = 900) -> str:
    """给 SVG 增加滚动容器，便于宽屏和小屏都能清晰查看。"""
    return f"""
    <div style="
        width: 100%;
        min-width: {min_width}px;
        padding: 18px 12px;
        box-sizing: border-box;
    ">
        {svg}
    </div>
    """


def tree_to_svg(tree) -> Optional[str]:
    """尝试用 svgling 把 nltk.Tree 转为 SVG。

    svgling 在部分环境中可能因为字体或浏览器渲染失败。
    调用方应在返回 None 时自动降级为文本树。
    """
    try:
        import svgling

        drawing = svgling.draw_tree(tree)
        if hasattr(drawing, "_repr_svg_"):
            return drawing._repr_svg_()
        if hasattr(drawing, "get_svg"):
            return drawing.get_svg()
        return None
    except Exception:
        return None


def svg_panel(svg: str) -> str:
    """生成适合 Streamlit components.html 展示的 SVG 面板。"""
    return f"""
    <html>
    <body style="margin:0;background:transparent;">
        <div style="
            overflow:auto;
            border:1px solid rgba(148,163,184,0.28);
            border-radius:8px;
            background:rgba(15,23,42,0.72);
            box-shadow:inset 0 0 0 1px rgba(255,255,255,0.03);
        ">
            {wrap_svg(svg)}
        </div>
    </body>
    </html>
    """


def escaped_pre(text: str) -> str:
    """把文本树包装成 HTML pre，保留缩进并避免 HTML 注入。"""
    return f"""
    <pre style="
        white-space:pre-wrap;
        overflow:auto;
        border:1px solid rgba(148,163,184,0.28);
        border-radius:8px;
        background:rgba(15,23,42,0.72);
        color:#e5e7eb;
        padding:18px;
        line-height:1.45;
        font-family:Cascadia Mono, Consolas, monospace;
    ">{escape(text)}</pre>
    """

