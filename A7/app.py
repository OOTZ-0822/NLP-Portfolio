"""Information Extraction & Knowledge Graph System 主程序。"""

import streamlit as st
import streamlit.components.v1 as components

from modules.kg_module import create_knowledge_graph_html
from modules.ner_module import create_bio_dataframe, highlight_entities, load_spacy_model
from modules.relation_module import create_relation_dataframe, extract_relations


st.set_page_config(
    page_title="信息抽取与知识图谱系统",
    layout="wide",
)

DEFAULT_TEXT = "Steve Jobs founded Apple in California."


@st.cache_resource
def get_nlp_model():
    """缓存并返回 spaCy 英文 NER 模型。"""
    return load_spacy_model()


def analyze_text(text):
    """使用 spaCy 分析文本并返回文档对象。"""
    nlp = get_nlp_model()
    return nlp(text)


def render_ner_tab():
    """渲染 NER 与 BIO Tagging 功能页面。"""
    st.header("命名实体识别 + BIO 标注")

    text = st.text_area(
        "请输入英文文本",
        value=DEFAULT_TEXT,
        height=160,
        key="ner_text",
    )

    show_bio = st.checkbox("显示 BIO 标注")

    if not text.strip():
        st.warning("请输入一段英文文本。")
        return

    try:
        nlp = get_nlp_model()
    except OSError:
        st.error("未安装 spaCy 模型 en_core_web_sm，请先安装项目依赖。")
        st.code("pip install -r requirements.txt")
        return

    doc = nlp(text)

    if show_bio:
        bio_df = create_bio_dataframe(doc)
        bio_lines = "\n".join(bio_df["token -> BIO tag"].tolist())
        st.code(bio_lines, language="text")
    else:
        highlighted_html = highlight_entities(doc)
        st.markdown(highlighted_html, unsafe_allow_html=True)


def render_relation_tab():
    """渲染关系抽取功能页面。"""
    st.header("关系抽取")

    text = st.text_area(
        "请输入用于关系抽取的英文文本",
        value=DEFAULT_TEXT,
        height=160,
        key="relation_text",
    )

    if not text.strip():
        st.warning("请输入一段英文文本。")
        return

    try:
        doc = analyze_text(text)
    except OSError:
        st.error("未安装 spaCy 模型 en_core_web_sm，请先安装项目依赖。")
        st.code("pip install -r requirements.txt")
        return

    entities, relations = extract_relations(doc)
    relation_df = create_relation_dataframe(relations)

    st.subheader("抽取到的关系")
    if relation_df.empty:
        st.info("暂未抽取到实体关系。")
    else:
        st.table(relation_df)

    with st.expander("查看识别到的实体"):
        st.write(entities)


def render_kg_tab():
    """渲染知识图谱功能页面。"""
    st.header("知识图谱")

    text = st.text_area(
        "请输入用于生成知识图谱的英文文本",
        value=DEFAULT_TEXT,
        height=160,
        key="kg_text",
    )

    if st.button("生成知识图谱", type="primary"):
        if not text.strip():
            st.warning("请输入一段英文文本。")
            return

        try:
            doc = analyze_text(text)
            entities, relations = extract_relations(doc)
            graph_html = create_knowledge_graph_html(entities, relations)
        except OSError:
            st.error("未安装 spaCy 模型 en_core_web_sm，请先安装项目依赖。")
            st.code("pip install -r requirements.txt")
            return
        except ModuleNotFoundError:
            st.error("未安装 pyvis，请先重新安装项目依赖。")
            st.code("pip install -r requirements.txt")
            return

        st.session_state["kg_entities"] = entities
        st.session_state["kg_relations"] = relations
        st.session_state["kg_html"] = graph_html

    if "kg_html" in st.session_state:
        relation_df = create_relation_dataframe(st.session_state["kg_relations"])
        st.subheader("图谱关系")
        if relation_df.empty:
            st.info("暂未抽取到实体关系，图谱中只显示实体节点。")
        else:
            st.table(relation_df)

        components.html(st.session_state["kg_html"], height=580, scrolling=True)


def main():
    """运行 Streamlit 应用主入口。"""
    st.title("信息抽取与知识图谱系统")

    tab_ner, tab_relation, tab_kg = st.tabs(
        ["命名实体识别", "关系抽取", "知识图谱"]
    )

    with tab_ner:
        render_ner_tab()

    with tab_relation:
        render_relation_tab()

    with tab_kg:
        render_kg_tab()


if __name__ == "__main__":
    main()
