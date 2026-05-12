"""Language Model Training & Comparison Platform 主程序。"""

import pandas as pd
import streamlit as st

from modules.ngram_model import (
    build_ngram_counts,
    calculate_joint_probability,
    create_top_ngram_chart,
    get_ngram_frequency_dataframe,
    tokenize_text,
)
from modules.perplexity import (
    create_perplexity_bar_chart,
    evaluate_perplexity,
    load_gpt2_perplexity_model,
)
from modules.rnn_lm import generate_text, train_char_rnn_lm
from modules.transformer_demo import (
    generate_with_gpt2,
    load_fill_mask_pipeline,
    load_text_generation_pipeline,
    predict_mask,
)
from utils.text_utils import clean_text, get_sample_corpus


# 配置 Streamlit 页面基础信息
st.set_page_config(
    page_title="Language Model Training & Comparison Platform",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_cached_fill_mask_pipeline():
    """缓存并返回 BERT fill-mask pipeline。"""
    return load_fill_mask_pipeline()


@st.cache_resource
def get_cached_text_generation_pipeline():
    """缓存并返回 GPT-2 text-generation pipeline。"""
    return load_text_generation_pipeline()


@st.cache_resource
def get_cached_gpt2_perplexity_model():
    """缓存并返回 GPT-2 perplexity 评估模型。"""
    return load_gpt2_perplexity_model()


def render_sidebar() -> str:
    """渲染侧边栏，并返回用户输入的示例文本。"""
    st.sidebar.title("NLP Teaching Platform")
    st.sidebar.markdown("用于教学演示的语言模型训练与对比平台。")

    st.sidebar.header("当前阶段")
    st.sidebar.info("当前版本包含 n-gram、RNN-LM、BERT/GPT-2 和 Perplexity 四个教学模块。")

    sample_text = st.sidebar.text_area(
        "输入一段文本用于展示预处理效果",
        value=get_sample_corpus(),
        height=140,
    )

    cleaned_text = clean_text(sample_text)
    st.sidebar.success("文本预处理完成")
    st.sidebar.caption(f"清洗后 token 数：{len(cleaned_text.split())}")

    return sample_text


def render_ngram_tab() -> None:
    """渲染 n-gram 与平滑方法标签页。"""
    st.header("n-gram & Smoothing")
    st.markdown(
        """
        本页用于演示 unigram、bigram、trigram 语言模型的频率统计与联合概率计算。
        可以通过 Add-One Smoothing 观察未登录 n-gram 的概率变化。
        """
    )
    st.info("不平滑时，未登录 n-gram 的概率为 0；平滑时使用 (count+1)/(context_count+V)。")

    corpus_text = st.text_area(
        "输入训练语料",
        value=(
            "I love natural language processing. "
            "I love language models. "
            "Language models learn from text."
        ),
        height=140,
        key="ngram_corpus_text",
    )
    test_sentence = st.text_input(
        "输入测试句子",
        value="I love language models",
        key="ngram_test_sentence",
    )

    col_order, col_smoothing, col_top = st.columns([1, 1, 1])
    with col_order:
        ngram_order = st.selectbox(
            "选择 n-gram 阶数",
            options=[1, 2, 3],
            format_func=lambda value: {1: "Unigram", 2: "Bigram", 3: "Trigram"}[value],
        )
    with col_smoothing:
        add_one_smoothing = st.checkbox("Add-One Smoothing", value=True)
    with col_top:
        top_k = st.number_input("Top n-gram 数量", min_value=3, max_value=20, value=10)

    train_tokens = tokenize_text(corpus_text)
    test_tokens = tokenize_text(test_sentence)

    if not train_tokens or not test_tokens:
        st.warning("请同时输入训练语料和测试句子。")
        return

    ngram_counts = build_ngram_counts(train_tokens, ngram_order)
    frequency_df = get_ngram_frequency_dataframe(ngram_counts)
    step_df, joint_probability, _ = calculate_joint_probability(
        train_tokens=train_tokens,
        test_tokens=test_tokens,
        n=ngram_order,
        add_one_smoothing=add_one_smoothing,
    )

    st.subheader("Tokenization")
    col_train_tokens, col_test_tokens = st.columns(2)
    with col_train_tokens:
        st.markdown("**训练语料 tokens**")
        st.write(train_tokens)
    with col_test_tokens:
        st.markdown("**测试句子 tokens**")
        st.write(test_tokens)

    st.subheader("n-gram 频率")
    col_freq, col_chart = st.columns([1, 1])
    with col_freq:
        st.dataframe(frequency_df, use_container_width=True)
    with col_chart:
        fig = create_top_ngram_chart(ngram_counts, top_k=int(top_k))
        st.pyplot(fig)

    st.subheader("每一步概率")
    st.dataframe(step_df, use_container_width=True)

    st.metric("最终联合概率", f"{joint_probability:.10f}")
    st.success("n-gram 概率计算完成。")


def render_rnn_tab() -> None:
    """渲染 RNN 语言模型训练标签页。"""
    st.header("Train Your Own RNN-LM")
    st.markdown(
        """
        本页使用 `torch.nn.RNN` 训练一个简单的字符级语言模型。
        模型会学习输入文本中的字符序列规律，并根据 seed 继续生成 50 个字符。
        """
    )
    st.info("为了保证训练速度，当前版本直接使用整段文本训练，不使用复杂 Dataset 类。")

    training_text = st.text_area(
        "输入训练文本",
        value=(
            "hello streamlit. hello language model. "
            "this is a tiny character level rnn demo. "
            "language models learn patterns from text."
        ),
        height=160,
        key="rnn_training_text",
    )

    col_left, col_right, col_third = st.columns(3)
    with col_left:
        hidden_size = st.slider("Hidden Size", 16, 256, 64, 16)
    with col_right:
        epochs = st.slider("Epochs", 1, 100, 20)
    with col_third:
        learning_rate = st.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001)

    if st.button("Start Training", type="primary"):
        if len(training_text) < 3 or len(set(training_text)) < 2:
            st.warning("训练文本太短，或字符种类太少，请输入更丰富的文本。")
        else:
            with st.spinner("正在训练字符级 RNN-LM..."):
                model, char2idx, idx2char, losses = train_char_rnn_lm(
                    text=training_text,
                    hidden_size=hidden_size,
                    epochs=epochs,
                    learning_rate=learning_rate,
                )
            st.session_state["rnn_model"] = model
            st.session_state["rnn_char2idx"] = char2idx
            st.session_state["rnn_idx2char"] = idx2char
            st.session_state["rnn_losses"] = losses
            st.success("训练完成。")

    if "rnn_losses" in st.session_state:
        st.subheader("Loss Curve")
        loss_df = pd.DataFrame({"loss": st.session_state["rnn_losses"]})
        st.line_chart(loss_df)

        st.subheader("字符词表")
        st.write(st.session_state["rnn_char2idx"])

        seed = st.text_input("输入 seed", value="hello", key="rnn_seed")
        if st.button("Generate 50 Characters"):
            generated = generate_text(
                model=st.session_state["rnn_model"],
                seed=seed,
                char2idx=st.session_state["rnn_char2idx"],
                idx2char=st.session_state["rnn_idx2char"],
                length=50,
            )
            st.markdown("**生成结果**")
            st.code(generated)


def render_transformer_tab() -> None:
    """渲染 BERT 与 GPT-2 对比标签页。"""
    st.header("BERT vs GPT-2")
    st.markdown(
        """
        本页使用 `transformers.pipeline` 演示两个经典 Transformer 任务：
        BERT 做 `[MASK]` 填空，GPT-2 做文本续写。
        """
    )
    st.info("首次运行会下载模型，请保持网络可用；下载完成后模型会被 Streamlit 缓存。")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("BERT fill-mask")
        mask_text = st.text_input(
            "输入包含 [MASK] 的句子",
            value="The man went to the [MASK].",
            key="bert_mask_text",
        )

        if st.button("Run BERT", key="run_bert"):
            if "[MASK]" not in mask_text:
                st.warning("请输入包含 [MASK] 的句子。")
            else:
                with st.spinner("正在加载 BERT 并预测 top5..."):
                    fill_mask_pipe = get_cached_fill_mask_pipeline()
                    predictions = predict_mask(fill_mask_pipe, mask_text, top_k=5)

                prediction_rows = [
                    {
                        "token": item["token_str"],
                        "score": item["score"],
                        "sequence": item["sequence"],
                    }
                    for item in predictions
                ]
                st.dataframe(pd.DataFrame(prediction_rows), use_container_width=True)
                st.success("BERT top5 prediction 完成。")

    with col_right:
        st.subheader("GPT-2 text-generation")
        prompt = st.text_area(
            "输入 prompt",
            value="Language models can",
            height=120,
            key="gpt2_prompt",
        )
        max_new_tokens = st.slider("生成 token 数", 20, 50, 30)

        if st.button("Run GPT-2", key="run_gpt2"):
            if not prompt.strip():
                st.warning("请输入 prompt。")
            else:
                with st.spinner("正在加载 GPT-2 并生成文本..."):
                    generator_pipe = get_cached_text_generation_pipeline()
                    outputs = generate_with_gpt2(generator_pipe, prompt, max_new_tokens)

                generated_text = outputs[0]["generated_text"]
                st.markdown("**生成结果**")
                st.code(generated_text)
                st.success("GPT-2 生成完成。")


def render_perplexity_tab() -> None:
    """渲染困惑度评估标签页。"""
    st.header("Perplexity Evaluation")
    st.markdown(
        """
        本页使用 `GPT2LMHeadModel` 计算英文句子的 CrossEntropyLoss 和 perplexity。
        Perplexity 越低，通常表示 GPT-2 对该句子的预测越不困惑。
        """
    )
    st.info("首次运行会加载 GPT-2；如果本地没有模型缓存，需要联网下载。")

    evaluation_text = st.text_area(
        "输入多句英文",
        value=(
            "The student studies natural language processing. "
            "Language models assign probabilities to sentences. "
            "A well trained model usually has lower perplexity."
        ),
        height=150,
        key="perplexity_text",
    )

    if st.button("Calculate Perplexity", type="primary"):
        if not evaluation_text.strip():
            st.warning("请输入至少一句英文。")
        else:
            with st.spinner("正在加载 GPT-2 并计算 perplexity..."):
                tokenizer, model = get_cached_gpt2_perplexity_model()
                perplexity_df = evaluate_perplexity(evaluation_text, tokenizer, model)

            if perplexity_df.empty:
                st.warning("没有识别到可评估的句子。")
            else:
                st.session_state["perplexity_df"] = perplexity_df
                st.success("Perplexity 计算完成。")

    if "perplexity_df" in st.session_state:
        perplexity_df = st.session_state["perplexity_df"]

        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("Sentence Loss / Perplexity")
            st.dataframe(perplexity_df, use_container_width=True)

        with col_right:
            st.subheader("PPL 柱状图")
            fig = create_perplexity_bar_chart(perplexity_df)
            st.pyplot(fig)


def main() -> None:
    """运行 Streamlit 教学平台主入口。"""
    sample_text = render_sidebar()

    st.title("Language Model Training & Comparison Platform")
    st.markdown(
        """
        这是一个面向 NLP 教学的语言模型训练与比较平台。
        页面包含传统 n-gram、字符级 RNN、Transformer pipeline 和 GPT-2 perplexity 评估。
        """
    )

    with st.expander("查看当前输入文本"):
        st.write(sample_text)

    tab_ngram, tab_rnn, tab_transformer, tab_perplexity = st.tabs(
        [
            "n-gram & smoothing",
            "Train your own RNN-LM",
            "BERT vs GPT-2",
            "Perplexity Evaluation",
        ]
    )

    with tab_ngram:
        render_ngram_tab()

    with tab_rnn:
        render_rnn_tab()

    with tab_transformer:
        render_transformer_tab()

    with tab_perplexity:
        render_perplexity_tab()


if __name__ == "__main__":
    main()
