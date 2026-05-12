# 语义分析综合测试平台 semantic_analysis_platform

这是一个面向 NLP 课程实验的 Streamlit Web 项目，用于集中展示统计语义、分布式语义、词向量、词类比、OOV 鲁棒性和简化句向量。

## 1. 项目简介

项目名称：`semantic_analysis_platform`

页面标题：语义分析综合测试平台

副标题：TF-IDF｜Word2Vec｜GloVe｜FastText｜Sent2Vec

项目内置一份 500-1000 词英文 NLP 科技语料，保存于：

```text
data/sample_corpus.txt
```

## 2. 功能说明

- TF-IDF 与 LSA：自动按句子切分语料，提取 Top5 关键词，展示 TF-IDF 矩阵，并用 Plotly 绘制 LSA 二维词语分布图。
- Word2Vec：支持 CBOW 与 Skip-Gram 两种架构，支持调节 `window` 与 `vector_size`，输出 Top5 相似词。
- GloVe 与词类比：使用 `gensim.downloader` 加载 `glove-twitter-25`，支持 `king - man + woman` 词类比和两个词的余弦相似度计算。
- FastText 与句向量：训练 FastText，比较 Word2Vec 与 FastText 对 OOV 的处理，并用 Average Pooling 实现简化 Sent2Vec。

## 3. 技术栈

- Python 3.10+
- Streamlit
- gensim
- scikit-learn
- nltk
- pandas
- plotly
- numpy
- matplotlib

## 4. 安装方法

进入项目目录：

```bash
cd D:\NLP\A3
```

安装依赖：

```bash
pip install -r requirements.txt
```

## 5. 运行方法

启动 Streamlit：

```bash
streamlit run app.py
```

首次运行时，程序会自动检查并下载 NLTK `punkt` 资源。GloVe 模型会在第一次点击 GloVe 功能按钮时自动下载并缓存；如果网络不可用，页面会给出中文提示。

## 6. TF-IDF 简介

TF-IDF 用词频和逆文档频率衡量一个词对某个文档的重要性。词在当前文档中越常见、在整个语料中越少见，权重通常越高。

## 7. Word2Vec 简介

Word2Vec 是经典神经词向量方法。CBOW 根据上下文预测中心词，训练速度较快；Skip-Gram 根据中心词预测上下文，对低频词更敏感。

## 8. GloVe 简介

GloVe 从全局词共现统计中学习词向量。它常用于展示线性语义关系，例如 `king - man + woman` 接近 `queen`。

## 9. FastText 简介

FastText 把单词表示为字符 n-gram 的组合，因此可以为拼写错误词、派生词和未登录词构造向量，OOV 鲁棒性通常优于 Word2Vec。

## 10. Sent2Vec 简介

本项目使用简化 Sent2Vec：对句子分词，获取每个词的词向量，对词向量做平均池化，然后用余弦相似度比较两个句子。这种方法透明、易讲解，适合课堂入门。

