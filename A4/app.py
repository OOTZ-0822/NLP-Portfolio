import html

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from utils.bert_module import compute_similarity, get_word_embedding
from utils.dependency_visualizer import render_dependency_graph
from utils.similarity import describe_similarity
from utils.srl_module import extract_semantic_roles
from utils.wsd_module import run_lesk


st.set_page_config(
    page_title="深层语义分析平台",
    layout="wide",
)


def inject_style() -> None:
    """注入轻量 CSS，让页面更接近课堂 Dashboard 展示风格。"""
    st.markdown(
        """
        <style>
        :root {
            --panel-border: rgba(125, 211, 252, 0.26);
            --panel-bg: rgba(20, 24, 33, 0.72);
            --accent: #38bdf8;
            --accent-2: #34d399;
            --accent-3: #f59e0b;
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.8rem;
        }

        .platform-header {
            border: 1px solid var(--panel-border);
            border-radius: 8px;
            padding: 1.3rem 1.45rem;
            background:
                linear-gradient(135deg, rgba(56, 189, 248, 0.12), rgba(52, 211, 153, 0.08)),
                rgba(15, 23, 42, 0.72);
            margin-bottom: 1.1rem;
        }

        .platform-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: clamp(2rem, 4vw, 3.4rem);
            line-height: 1.08;
            letter-spacing: 0;
        }

        .platform-subtitle {
            color: rgba(226, 232, 240, 0.86);
            font-size: 1.02rem;
            margin: 0;
        }

        .metric-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.8rem;
            margin: 0.75rem 0 1.1rem 0;
        }

        .metric-card {
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 8px;
            padding: 0.9rem 1rem;
            background: rgba(30, 41, 59, 0.58);
            min-height: 5.3rem;
        }

        .metric-card strong {
            display: block;
            color: #e2e8f0;
            font-size: 1rem;
            margin-bottom: 0.3rem;
        }

        .metric-card span {
            color: rgba(226, 232, 240, 0.7);
            font-size: 0.9rem;
        }

        .info-panel {
            border: 1px solid rgba(148, 163, 184, 0.24);
            border-radius: 8px;
            padding: 1rem 1.1rem;
            background: rgba(15, 23, 42, 0.48);
            margin: 0.65rem 0 1rem 0;
        }

        .info-panel h3 {
            margin: 0 0 0.5rem 0;
            font-size: 1.08rem;
            letter-spacing: 0;
        }

        .info-panel p,
        .info-panel li {
            color: rgba(226, 232, 240, 0.78);
            line-height: 1.72;
        }

        .code-label {
            color: var(--accent);
            font-weight: 700;
        }

        .small-muted {
            color: rgba(226, 232, 240, 0.66);
            font-size: 0.9rem;
        }

        @media (max-width: 820px) {
            .metric-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }

        @media (max-width: 520px) {
            .metric-strip {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """渲染页面主标题和课程展示要点。"""
    st.markdown(
        """
        <section class="platform-header">
            <h1>深层语义分析平台</h1>
            <p class="platform-subtitle">WSD｜BERT Contextual Embedding｜SRL｜Dependency Parsing</p>
        </section>
        <section class="metric-strip">
            <div class="metric-card">
                <strong>WSD</strong>
                <span>词义消歧，判断同形词在上下文中的具体含义。</span>
            </div>
            <div class="metric-card">
                <strong>BERT</strong>
                <span>动态上下文向量，比较不同句子中的词义距离。</span>
            </div>
            <div class="metric-card">
                <strong>SRL</strong>
                <span>抽取谓词、施事者、受事者、地点和时间角色。</span>
            </div>
            <div class="metric-card">
                <strong>Dependency</strong>
                <span>用句法依存关系辅助理解语义结构。</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_synset_result(title: str, result: dict) -> None:
    """把 Lesk 的 Synset 结果以稳定格式展示出来。"""
    st.subheader(title)

    if not result.get("found"):
        st.warning("未找到合适的 Synset。可以尝试换一个目标词，或输入更完整的英文上下文。")
        return

    examples = result.get("examples") or []
    example_text = "\n".join(f"- {item}" for item in examples) if examples else "暂无示例"

    st.markdown(
        f"""
        <div class="info-panel">
            <p><span class="code-label">Synset:</span><br>{html.escape(result["synset"])}</p>
            <p><span class="code-label">Definition:</span><br>{html.escape(result["definition"])}</p>
            <p><span class="code-label">Examples:</span><br>{html.escape(example_text).replace(chr(10), "<br>")}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_wsd_tab() -> None:
    """词义消歧与 BERT 上下文向量展示。"""
    st.markdown("### 词义消歧 WSD")

    with st.container(border=True):
        left, middle, right = st.columns([1.25, 0.75, 1.25])
        with left:
            sentence_1 = st.text_area(
                "句子输入框",
                value="I went to the bank to deposit my money.",
                height=105,
                help="请输入包含目标词的英文句子。",
            )
        with middle:
            target_word = st.text_input(
                "目标词输入框",
                value="bank",
                help="目标词会用于 Lesk 词义消歧和 BERT 向量抽取。",
            )
        with right:
            sentence_2 = st.text_area(
                "第二句输入框",
                value="I sat by the river bank.",
                height=105,
                help="第二个上下文用于对比同一目标词的动态语义向量。",
            )

    st.divider()

    lesk_col, bert_col = st.columns([1, 1])

    with lesk_col:
        with st.container(border=True):
            st.markdown("#### 传统 WSD：Lesk 算法")
            try:
                first_result = run_lesk(sentence_1, target_word)
                second_result = run_lesk(sentence_2, target_word)
                render_synset_result("句子 1 的词义判断", first_result)
                render_synset_result("句子 2 的词义判断", second_result)
            except Exception as exc:
                st.error(f"Lesk 分析失败：{exc}")

    with bert_col:
        with st.container(border=True):
            st.markdown("#### BERT 上下文向量")
            try:
                with st.spinner("正在加载 bert-base-uncased 并计算上下文向量..."):
                    vector_1 = get_word_embedding(sentence_1, target_word)
                    vector_2 = get_word_embedding(sentence_2, target_word)
                    score = compute_similarity(vector_1, vector_2)

                st.metric("Contextual Similarity", f"{score:.2f}")
                st.progress(max(0.0, min(1.0, (score + 1.0) / 2.0)))
                st.caption(f"相似度解释：{describe_similarity(score)}")

                detail_df = pd.DataFrame(
                    [
                        {"项目": "句子 1 向量维度", "结果": len(vector_1)},
                        {"项目": "句子 2 向量维度", "结果": len(vector_2)},
                        {"项目": "模型", "结果": "bert-base-uncased"},
                    ]
                )
                st.dataframe(detail_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"BERT 向量计算失败：{exc}")
                st.info("请确认网络可访问 Hugging Face，或本地已经缓存 bert-base-uncased。")

    st.markdown(
        """
        <div class="info-panel">
            <h3>教学说明</h3>
            <ul>
                <li>Lesk 基于词典释义匹配：它会比较上下文词语与 WordNet 释义之间的重叠。</li>
                <li>BERT 使用动态上下文向量：目标词的表示会受到整句话影响。</li>
                <li>同一个词在不同上下文中，向量表示不同，因此可以用余弦相似度观察语义差异。</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_srl_tab() -> None:
    """基于 spaCy 依存分析的启发式 SRL 展示。"""
    st.markdown("### 语义角色标注")

    if "srl_text" not in st.session_state:
        st.session_state.srl_text = "Apple is manufacturing new smartphones in China this year."

    top_left, top_right = st.columns([0.78, 0.22])
    with top_right:
        if st.button("加载经典测试句", use_container_width=True):
            st.session_state.srl_text = "Chengfei Company is manufacturing civil aircrafts."

    with top_left:
        st.text_area(
            "请输入英文句子",
            key="srl_text",
            height=105,
            help="系统会使用 spaCy dependency parsing 近似抽取语义角色。",
        )

    st.divider()

    role_col, dep_col = st.columns([0.42, 0.58])

    with role_col:
        with st.container(border=True):
            st.markdown("#### SRL 角色表")
            try:
                with st.spinner("正在加载 spaCy 模型并抽取语义角色..."):
                    roles = extract_semantic_roles(st.session_state.srl_text)
                role_df = pd.DataFrame(roles, columns=["Role", "Content"])
                st.dataframe(role_df, use_container_width=True, hide_index=True)
            except Exception as exc:
                st.error(f"语义角色抽取失败：{exc}")
                st.info("请确认网络可访问 spaCy 模型下载地址，或本地已经安装 en_core_web_sm。")

    with dep_col:
        with st.container(border=True):
            st.markdown("#### Dependency Graph")
            try:
                dep_html = render_dependency_graph(st.session_state.srl_text)
                components.html(dep_html, height=390, scrolling=True)
            except Exception as exc:
                st.error(f"依存关系图渲染失败：{exc}")

    st.markdown(
        """
        <div class="info-panel">
            <h3>依存图说明</h3>
            <ul>
                <li>谓词与论元关系可通过依存关系体现，ROOT / VERB 通常是句子的核心 Predicate。</li>
                <li>nsubj：施事者，常映射为 A0。</li>
                <li>dobj：受事者，常映射为 A1。</li>
                <li>prep + pobj：介词短语结构，本实验近似映射为 AM-LOC。</li>
                <li>DATE / TIME 时间实体：本实验映射为 AM-TMP。</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


inject_style()
render_header()

tab_wsd, tab_srl = st.tabs(["词义消歧 WSD", "语义角色标注 SRL"])

with tab_wsd:
    render_wsd_tab()

with tab_srl:
    render_srl_tab()
