# 篇章分析综合平台 discourse_analysis_platform

这是一个用于 NLP 课程实验和课堂展示的 Streamlit Web 项目，主题是“篇章分析综合平台”。平台把 EDU 话语分割、浅层篇章关系分析、指代消解放在同一个中文 Dashboard 中，方便观察不同篇章分析任务的输入、输出和可视化效果。

## 1. 项目简介

项目路径：`D:\NLP\A5`

应用入口：`app.py`

系统会自动尝试下载 spaCy 英文模型 `en_core_web_sm`，fastcoref 首次运行时会自动从 Hugging Face 获取依赖模型。若网络不可用，页面会启用本地 fallback，优先保证实验展示可以启动。

## 2. 功能说明

- 话语分割 EDU：从 NeuralEDUSeg 的 RST 数据目录抓取小样本，解析 `.edus` 文件中的 Ground Truth EDU，并与 spaCy 规则 Baseline 对比。
- 浅层篇章分析：使用 PDTB 显式连接词词典识别 Temporal、Contingency、Comparison、Expansion 四类关系，展示连接词、类别、Arg1 和 Arg2。
- 指代消解：优先使用 fastcoref 提取 Coreference Clusters，并将同一实体的 mention 用相同颜色高亮。

## 3. 技术栈

- Python 3.10+
- Streamlit
- spaCy
- requests
- pandas
- fastcoref
- transformers
- torch
- numpy

## 4. 安装方法

```bash
cd /d D:\NLP\A5
pip install -r requirements.txt
```

建议使用 Python 3.10 或 3.11 的虚拟环境。`torch` 和 `fastcoref` 安装体积较大，首次安装需要一些时间。

## 5. 运行方法

```bash
streamlit run app.py
```

浏览器打开 Streamlit 给出的本地地址即可使用。

## 6. EDU 简介

EDU 是 Elementary Discourse Unit，即最小话语单元。篇章分析通常先把文本切成 EDU，再进一步判断 EDU 之间的修辞关系或篇章结构。EDU 边界可能出现在句末、从句、插入结构、显式连接词附近。

## 7. PDTB 简介

PDTB 是 Penn Discourse Treebank。它用连接词和论元描述篇章关系，常见字段包括 Connective、Arg1、Arg2 和 Relation Sense。本项目用一个小型显式连接词词典演示 PDTB 风格的浅层分析流程。

## 8. Coreference Resolution 简介

Coreference Resolution 指代消解用于识别文本中指向同一实体的多个 mention。例如 `Barack Obama`、`He`、`His` 可以形成同一个 cluster。指代消解对信息抽取、问答、摘要和篇章理解都很重要。

## 9. Mention Ranking 简介

Mention Ranking 是现代指代消解中的核心思想之一。模型会为当前 mention 构造候选先行词，并对候选 mention pair 打分，选择最可能与当前 mention 共指的对象，最终形成 Coreference Clusters。

## 10. Neural Discourse Parsing 简介

Neural Discourse Parsing 使用神经网络学习 EDU 边界和篇章关系。相比纯规则方法，神经模型可以利用上下文表示、长距离依赖和注意力机制。NeuralEDUSeg 中的 Restricted Self-attention 思路可以帮助模型更好地关注局部和跨片段边界线索。

## 目录结构

```text
D:\NLP\A5
├── app.py
├── requirements.txt
├── README.md
├── utils
│   ├── edu_segmenter.py
│   ├── discourse_parser.py
│   ├── coref_module.py
│   ├── visualization.py
│   └── data_loader.py
└── assets
```

## 课堂展示建议

先打开“话语分割 EDU”观察规则切分和 Ground Truth 的差异，再进入“浅层篇章分析”查看 `although` 的 Comparison 关系，最后在“指代消解”中运行 fastcoref，观察 `Barack Obama`、`He`、`His` 如何被聚合为同一实体。
