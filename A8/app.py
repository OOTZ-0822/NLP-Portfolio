from __future__ import annotations

import html

import streamlit as st

st.set_page_config(
    page_title="机器翻译机制对比与评测平台",
    layout="wide",
)

from utils.bleu_eval import calculate_bleu
from utils.rule_based import rule_based_translate
from utils.translator import translate_text


SAMPLE_SENTENCE = "It rains cats and dogs."
SAMPLE_REFERENCE = "下大雨了。"


def init_session_state() -> None:
    defaults = {
        "nmt_result": "",
        "compare_rule_result": "",
        "compare_nmt_result": "",
        "bleu_candidate": "",
        "bleu_score": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_styles() -> None:
    st.markdown(
        """
        <style>
        .app-note {
            color: #4b5563;
            font-size: 0.98rem;
            line-height: 1.7;
            margin-bottom: 0.6rem;
        }
        .sample-text {
            display: inline-block;
            padding: 0.25rem 0.55rem;
            border: 1px solid #d1d5db;
            border-radius: 6px;
            background: #f9fafb;
            color: #111827;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }
        .result-box {
            min-height: 150px;
            padding: 1rem;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            background: #f8fafc;
            color: #111827;
            line-height: 1.75;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .result-title {
            margin: 0 0 0.55rem 0;
            font-weight: 700;
            color: #111827;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sample_sentence() -> None:
    st.markdown(
        f"示例句子：<span class='sample-text'>{html.escape(SAMPLE_SENTENCE)}</span>",
        unsafe_allow_html=True,
    )


def render_result_box(title: str, content: str) -> None:
    safe_title = html.escape(title)
    safe_content = html.escape(content) if content else "暂无结果"
    st.markdown(
        f"""
        <div class="result-box">
            <div class="result-title">{safe_title}</div>
            <div>{safe_content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_nmt_tab() -> None:
    st.subheader("神经机器翻译（NMT）")
    st.markdown(
        "<div class='app-note'>观察 NMT 如何处理上下文、多义词、俚语等问题。</div>",
        unsafe_allow_html=True,
    )
    render_sample_sentence()
    st.divider()

    source_text = st.text_area(
        "请输入英文句子",
        value=SAMPLE_SENTENCE,
        height=120,
        key="nmt_source_text",
    )

    if st.button("开始翻译", type="primary", key="nmt_translate_button"):
        if not source_text.strip():
            st.warning("请输入需要翻译的英文句子。")
        else:
            try:
                with st.spinner("模型翻译中..."):
                    st.session_state.nmt_result = translate_text(source_text)
                st.success("翻译完成。")
            except Exception as exc:
                st.error(f"翻译失败：{exc}")

    render_result_box("中文译文", st.session_state.nmt_result)


def render_compare_tab() -> None:
    st.subheader("基于规则的直译 vs NMT 对比")
    st.markdown(
        """
        <div class='app-note'>
        规则翻译无法理解上下文，无法处理语序，也无法处理一词多义；这里用它和 NMT 并排展示传统机器翻译的缺陷。
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sample_sentence()
    st.divider()

    source_text = st.text_area(
        "请输入英文句子",
        value=SAMPLE_SENTENCE,
        height=120,
        key="compare_source_text",
    )

    if st.button("生成对比结果", type="primary", key="compare_translate_button"):
        if not source_text.strip():
            st.warning("请输入需要翻译的英文句子。")
        else:
            st.session_state.compare_rule_result = rule_based_translate(source_text)
            try:
                with st.spinner("模型翻译中..."):
                    st.session_state.compare_nmt_result = translate_text(source_text)
                st.success("对比结果已生成。")
            except Exception as exc:
                st.error(f"NMT 翻译失败：{exc}")

    left_col, right_col = st.columns(2)
    with left_col:
        render_result_box("基于规则的逐词直译", st.session_state.compare_rule_result)
    with right_col:
        render_result_box("NMT 神经网络翻译", st.session_state.compare_nmt_result)


def render_bleu_tab() -> None:
    st.subheader("BLEU 自动评测")
    st.markdown(
        """
        <div class='app-note'>
        BLEU 越高表示机器译文越接近参考译文。BLEU 基于 n-gram 匹配，但它无法真正理解语义。
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_sample_sentence()
    st.divider()

    source_text = st.text_area(
        "英文原文",
        value=SAMPLE_SENTENCE,
        height=90,
        key="bleu_source_text",
    )
    reference = st.text_area(
        "参考译文 Reference",
        value=SAMPLE_REFERENCE,
        height=90,
        key="bleu_reference_text",
    )

    if st.button("使用 NMT 自动生成 Candidate", key="bleu_generate_button"):
        if not source_text.strip():
            st.warning("请输入英文原文后再生成候选译文。")
        else:
            try:
                with st.spinner("模型翻译中..."):
                    st.session_state.bleu_candidate = translate_text(source_text)
                st.success("候选译文已生成。")
            except Exception as exc:
                st.error(f"候选译文生成失败：{exc}")

    candidate = st.text_area(
        "候选译文 Candidate",
        height=100,
        key="bleu_candidate",
        placeholder="可手动输入候选译文，也可点击上方按钮自动生成。",
    )

    if st.button("计算 BLEU 分数", type="primary", key="bleu_calculate_button"):
        if not reference.strip() or not candidate.strip():
            st.warning("请填写参考译文和候选译文。")
        else:
            score = calculate_bleu(reference, candidate)
            st.session_state.bleu_score = score

    if st.session_state.bleu_score is not None:
        score = float(st.session_state.bleu_score)
        st.metric("BLEU Score", f"{score * 100:.2f}")
        st.progress(max(0.0, min(1.0, score)))


def main() -> None:
    init_session_state()
    render_styles()

    st.title("机器翻译机制对比与评测平台")
    st.markdown(
        "<div class='app-note'>使用神经机器翻译、规则直译和 BLEU 指标观察机器翻译机制差异。</div>",
        unsafe_allow_html=True,
    )
    st.divider()

    nmt_tab, compare_tab, bleu_tab = st.tabs(
        ["神经机器翻译（NMT）", "规则直译 vs NMT 对比", "BLEU 自动评测"]
    )

    with nmt_tab:
        render_nmt_tab()
    with compare_tab:
        render_compare_tab()
    with bleu_tab:
        render_bleu_tab()


if __name__ == "__main__":
    main()
