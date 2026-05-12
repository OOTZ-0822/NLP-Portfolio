# Language Model Training & Comparison Platform

这是一个使用 Streamlit 构建的 NLP 教学平台。项目目标是逐步实现语言模型训练、对比与评估流程。

## 当前阶段

第一阶段只实现项目工程结构和页面布局，所有数据均为 mock 数据，不加载和训练真实 AI 模型。

## 功能页面

- n-gram & smoothing
- Train your own RNN-LM
- BERT vs GPT-2
- Perplexity Evaluation

## 技术栈

- Python
- Streamlit
- nltk
- torch
- transformers
- matplotlib
- pandas

## 目录结构

```text
project/
├── app.py
├── requirements.txt
├── README.md
│
├── modules/
│   ├── __init__.py
│   ├── ngram_model.py
│   ├── rnn_lm.py
│   ├── transformer_demo.py
│   └── perplexity.py
│
├── utils/
│   ├── __init__.py
│   ├── text_utils.py
│   └── plotting.py
│
└── assets/
```

## 运行方法

安装依赖：

```bash
pip install -r requirements.txt
```

启动应用：

```bash
streamlit run app.py
```

浏览器打开 Streamlit 输出的本地地址即可查看平台页面。

