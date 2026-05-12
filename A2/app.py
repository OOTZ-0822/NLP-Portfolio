"""双视角句法透视仪 Streamlit 主应用。"""

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from utils.argument_extractor import extract_core_arguments
from utils.constituency_parser import parse_constituency
from utils.dependency_parser import dependency_parse, render_dependency_svg
from utils.visualization import escaped_pre, svg_panel, tree_to_svg


DEFAULT_SENTENCE = "The boy saw the man with the telescope."
SECOND_AMBIGUITY_SENTENCE = "Fruit flies like a banana."


st.set_page_config(
    page_title="句法分析可视化平台",
    layout="wide",
)


def inject_style() -> None:
    """注入页面样式，保持科技风并兼容深色主题。"""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                linear-gradient(135deg, #08111f 0%, #102033 48%, #171827 100%);
            color: #e5e7eb;
        }
        .block-container {
            padding-top: 1.7rem;
            padding-bottom: 3rem;
            max-width: 1440px;
        }
        .hero {
            border: 1px solid rgba(125, 211, 252, 0.26);
            border-radius: 8px;
            padding: 22px 24px;
            background:
                linear-gradient(120deg, rgba(14, 165, 233, 0.14), rgba(20, 184, 166, 0.10)),
                rgba(15, 23, 42, 0.70);
            box-shadow: 0 18px 55px rgba(0, 0, 0, 0.26);
        }
        .hero h1 {
            margin: 0 0 8px 0;
            font-size: clamp(2rem, 4vw, 3.4rem);
            line-height: 1.08;
            letter-spacing: 0;
            color: #f8fafc;
        }
        .hero p {
            margin: 0;
            color: #bae6fd;
            font-size: 1.06rem;
        }
        .tech-card {
            border: 1px solid rgba(148, 163, 184, 0.28);
            border-radius: 8px;
            padding: 16px 18px;
            background: rgba(15, 23, 42, 0.74);
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.025);
            min-height: 100%;
        }
        .tech-card h3 {
            margin: 0 0 10px 0;
            font-size: 1.05rem;
            letter-spacing: 0;
            color: #e0f2fe;
        }
        .tech-card p, .tech-card li {
            color: #cbd5e1;
            line-height: 1.7;
        }
        .chip-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-top: 12px;
        }
        .chip {
            border: 1px solid rgba(45, 212, 191, 0.35);
            border-radius: 8px;
            padding: 6px 10px;
            color: #ccfbf1;
            background: rgba(13, 148, 136, 0.12);
            font-size: 0.88rem;
        }
        div[data-testid="stTabs"] button {
            border-radius: 8px 8px 0 0;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 8px;
            overflow: hidden;
        }
        .small-note {
            color: #94a3b8;
            font-size: 0.92rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def token_table(doc) -> pd.DataFrame:
    """生成 Token、POS、Dependency 三列表格。"""
    return pd.DataFrame(
        [
            {
                "Token": token.text,
                "POS": f"{token.pos_} / {token.tag_}",
                "Dependency": token.dep_,
            }
            for token in doc
        ]
    )


def dependency_rows(doc) -> pd.DataFrame:
    """生成更详细的依存关系表，便于课堂观察。"""
    return pd.DataFrame(
        [
            {
                "单词": token.text,
                "词性": f"{token.pos_} / {token.tag_}",
                "依存关系": token.dep_,
                "Head": "ROOT" if token.head == token else token.head.text,
            }
            for token in doc
        ]
    )


def ambiguity_explanation(text: str, doc) -> str:
    """根据 spaCy 当前输出生成歧义观察说明。"""
    lower_text = text.lower().strip()

    if lower_text == DEFAULT_SENTENCE.lower():
        with_token = next((token for token in doc if token.text.lower() == "with"), None)
        if with_token is None:
            return "当前句子包含 PP Attachment Ambiguity，但未检测到 with 短语。"

        head = with_token.head.text
        if with_token.head.text.lower() == "saw":
            reading = "模型倾向于把 with the telescope 连接到 saw，解释为“用望远镜看”。"
        elif with_token.head.text.lower() == "man":
            reading = "模型倾向于把 with the telescope 连接到 man，解释为“拿着望远镜的人”。"
        else:
            reading = f"模型把 with 连接到 {head}，需要结合上下文进一步判断。"

        return (
            f"{reading}\n\n"
            "教学观察：同一个介词短语既可能修饰动作，也可能修饰名词，"
            "这正是经典的 PP Attachment Ambiguity。"
        )

    if lower_text == SECOND_AMBIGUITY_SENTENCE.lower():
        flies = next((token for token in doc if token.text.lower() == "flies"), None)
        like = next((token for token in doc if token.text.lower() == "like"), None)
        flies_desc = "未识别到 flies"
        like_desc = "未识别到 like"
        if flies is not None:
            flies_desc = f"flies 当前被识别为 {flies.pos_} / {flies.tag_}，依存关系为 {flies.dep_}"
        if like is not None:
            like_desc = f"like 当前被识别为 {like.pos_} / {like.tag_}，依存关系为 {like.dep_}"
        return (
            f"{flies_desc}；{like_desc}。\n\n"
            "教学观察：Fruit flies like a banana 既可以读作“果蝇喜欢香蕉”，"
            "也可以被玩笑式地读作“水果像香蕉一样飞”。POS 选择会直接改变句法结构。"
        )

    root = next((token for token in doc if token.dep_ == "ROOT"), None)
    if root is None:
        return "请观察 POS 与 Dependency 表格，判断模型选择了哪一种句法路径。"
    return f"当前句子的核心谓词是 {root.text}，可结合 Head 和 Dependency 观察修饰关系。"


def render_header() -> None:
    """页面头部。"""
    st.markdown(
        """
        <div class="hero">
            <h1>双视角句法透视仪</h1>
            <p>依存句法｜成分句法｜句法歧义｜核心论元提取</p>
            <div class="chip-row">
                <span class="chip">Dependency Parsing</span>
                <span class="chip">Constituency Parsing</span>
                <span class="chip">PP Attachment Ambiguity</span>
                <span class="chip">Core Arguments</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_input_area() -> str:
    """顶部输入区域。"""
    if "input_text" not in st.session_state:
        st.session_state.input_text = DEFAULT_SENTENCE

    def load_default_sentence() -> None:
        st.session_state.input_text = DEFAULT_SENTENCE

    st.divider()
    left, right = st.columns([0.72, 0.28], vertical_alignment="bottom")
    with left:
        st.text_area(
            "输入英文句子",
            key="input_text",
            height=92,
            placeholder="请输入一个英文句子，例如 The boy saw the man with the telescope.",
        )
    with right:
        st.markdown("<div class='small-note'>课堂展示建议从经典歧义句开始。</div>", unsafe_allow_html=True)
        st.button("加载示例句子", use_container_width=True, on_click=load_default_sentence)

    text = st.session_state.input_text.strip()
    if not text:
        st.warning("请输入至少一个英文句子。")
        return DEFAULT_SENTENCE
    return text


def render_dependency_tab(text: str) -> None:
    """Tab 1：依存关系。"""
    st.subheader("依存句法图")
    col_graph, col_note = st.columns([0.72, 0.28])

    with col_graph:
        with st.spinner("正在生成依存句法图..."):
            doc = dependency_parse(text)
            svg = render_dependency_svg(doc)
        components.html(svg_panel(svg), height=430, scrolling=True)

    with col_note:
        st.markdown(
            """
            <div class="tech-card">
                <h3>关系速查</h3>
                <ul>
                    <li><b>Root</b> 表示句子核心谓词</li>
                    <li><b>nsubj</b> 表示主语</li>
                    <li><b>dobj</b> 表示宾语</li>
                    <li><b>pobj</b> 表示介词宾语</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    st.markdown("#### Token 级依存结果")
    st.dataframe(dependency_rows(doc), use_container_width=True, hide_index=True)


def render_constituency_tab(text: str) -> None:
    """Tab 2：成分结构。"""
    st.subheader("成分句法树")
    left, right = st.columns([0.72, 0.28])

    with left:
        with st.spinner("正在加载 benepar 并生成成分树，首次运行可能需要下载模型..."):
            try:
                result = parse_constituency(text)
            except Exception as exc:
                st.error("成分句法分析暂时失败。请检查网络或依赖安装后重新运行。")
                st.exception(exc)
                return

        for index, item in enumerate(result["trees"], start=1):
            st.markdown(f"#### 句子 {index}")
            st.caption(item["sentence"])
            tree_svg = tree_to_svg(item["tree"])
            if tree_svg:
                components.html(svg_panel(tree_svg), height=520, scrolling=True)
            else:
                st.info("svgling 图形化渲染失败，已自动降级为缩进文本树。")
                components.html(escaped_pre(item["pretty"]), height=520, scrolling=True)

    with right:
        st.markdown(
            """
            <div class="tech-card">
                <h3>成分标签</h3>
                <ul>
                    <li><b>S</b>：句子</li>
                    <li><b>NP</b>：名词短语</li>
                    <li><b>VP</b>：动词短语</li>
                    <li><b>PP</b>：介词短语</li>
                </ul>
                <p>成分句法关注“短语如何组合成句子”，适合观察层级结构。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_ambiguity_tab() -> None:
    """Tab 3：句法歧义分析。"""
    st.subheader("句法歧义观察")

    if "ambiguity_text" not in st.session_state:
        st.session_state.ambiguity_text = DEFAULT_SENTENCE

    def load_second_ambiguity_sentence() -> None:
        st.session_state.ambiguity_text = SECOND_AMBIGUITY_SENTENCE

    top_left, top_right = st.columns([0.68, 0.32], vertical_alignment="bottom")
    with top_left:
        st.text_input("歧义分析句子", key="ambiguity_text")
    with top_right:
        st.button(
            "Fruit flies like a banana.",
            use_container_width=True,
            on_click=load_second_ambiguity_sentence,
        )

    st.markdown(
        """
        <div class="tech-card">
            <h3>观察任务</h3>
            <p>对于 <b>The boy saw the man with the telescope.</b>，重点观察
            <b>with the telescope</b> 到底属于 <b>saw</b>（用望远镜看），
            还是属于 <b>man</b>（拿着望远镜的人）。</p>
            <p>对于 <b>Fruit flies like a banana.</b>，重点观察
            <b>flies</b> 被识别为动词还是名词，以及 <b>like</b> 被识别为动词还是介词。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.spinner("正在分析歧义句..."):
        doc = dependency_parse(st.session_state.ambiguity_text)

    col_table, col_text = st.columns([0.55, 0.45])
    with col_table:
        st.markdown("#### POS 与依存关系")
        st.dataframe(token_table(doc), use_container_width=True, hide_index=True)

    with col_text:
        st.markdown("#### 句法结构解释")
        st.info(ambiguity_explanation(st.session_state.ambiguity_text, doc))

    st.divider()
    st.markdown("#### 依存图辅助观察")
    components.html(svg_panel(render_dependency_svg(doc)), height=390, scrolling=True)


def render_argument_tab(text: str) -> None:
    """Tab 4：核心论元提取器。"""
    st.subheader("核心论元提取器")
    left, right = st.columns([0.62, 0.38])

    with left:
        with st.spinner("正在从依存分析结果中提取核心论元..."):
            doc = dependency_parse(text)
            rows = extract_core_arguments(doc)
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.warning("当前句子中没有提取到 Root、nsubj、dobj 或 pobj。")

    with right:
        st.markdown(
            """
            <div class="tech-card">
                <h3>提取规则</h3>
                <p>本模块遍历 spaCy 的依存分析结果，抽取：</p>
                <ul>
                    <li><b>ROOT</b>：句子核心谓词</li>
                    <li><b>nsubj</b>：主语</li>
                    <li><b>dobj</b>：直接宾语</li>
                    <li><b>pobj</b>：介词宾语</li>
                </ul>
                <p>这类信息常用于信息抽取、事件抽取和语义角色分析入门。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    """应用入口。"""
    inject_style()
    render_header()
    text = render_input_area()

    tab_dep, tab_const, tab_amb, tab_args = st.tabs(
        ["依存关系", "成分结构", "歧义分析", "核心论元提取"]
    )

    with tab_dep:
        render_dependency_tab(text)
    with tab_const:
        render_constituency_tab(text)
    with tab_amb:
        render_ambiguity_tab()
    with tab_args:
        render_argument_tab(text)


if __name__ == "__main__":
    main()
