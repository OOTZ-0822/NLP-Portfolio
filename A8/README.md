# 机器翻译机制对比与评测平台

这是一个基于 Python 3.10+、Streamlit、Transformers 和 NLTK 的机器翻译教学与评测平台。项目通过神经机器翻译、规则逐词直译和 BLEU 自动评测，展示不同机器翻译机制的特点与局限。

## 项目结构

```text
D:\NLP\A8
├── app.py
├── requirements.txt
├── README.md
├── utils
│   ├── translator.py
│   ├── rule_based.py
│   └── bleu_eval.py
└── assets
```

## 安装方法

建议使用 Python 3.10 或更高版本。

```bash
pip install -r requirements.txt
```

## 运行方法

在项目目录 `D:\NLP\A8` 下运行：

```bash
streamlit run app.py
```

首次运行 NMT 功能时，程序会自动从 Hugging Face 下载模型文件。下载完成后，Streamlit 会缓存模型，避免在同一次服务运行中重复加载。

项目将 `transformers` 约束在 4.x 版本，以确保标准 `translation` pipeline 可用。

## 模块介绍

### 1. 神经机器翻译（NMT）

第一个 Tab 使用 Hugging Face Transformers 的 `pipeline` 调用 `Helsinki-NLP/opus-mt-en-zh` 模型，实现英文到中文的神经机器翻译。页面提供示例句子：

```text
It rains cats and dogs.
```

该模块用于观察 NMT 如何处理上下文、多义词、俚语等问题。

### 2. 基于规则的直译 vs NMT 对比

第二个 Tab 左侧展示基于 Python 字典的逐词直译，右侧展示 NMT 神经网络翻译。规则翻译只按空格切分文本，并逐个查询英汉词典，未命中的词会保留原文。

该模块用于展示传统规则机器翻译的缺陷，例如无法理解上下文、无法处理语序、无法处理一词多义。

### 3. BLEU 自动评测

第三个 Tab 提供英文原文、参考译文 Reference、候选译文 Candidate 三个输入框。Candidate 可以手动输入，也可以点击按钮自动调用 NMT 生成。系统使用 NLTK 的 `sentence_bleu` 计算 BLEU 分数。

## BLEU 原理简介

BLEU 是机器翻译中常用的自动评测指标，核心思想是比较候选译文和参考译文之间的 n-gram 重合程度。重合越多，BLEU 分数通常越高，说明候选译文在表面形式上越接近参考译文。

本项目对中文按字符切分，并使用 smoothing function 平滑短句计算结果。需要注意的是，BLEU 只衡量 n-gram 匹配程度，无法真正理解语义，因此高 BLEU 不一定代表译文完全正确，低 BLEU 也不一定代表译文不可接受。

## Hugging Face 模型说明

项目使用的模型为：

```text
Helsinki-NLP/opus-mt-en-zh
```

该模型来自 Helsinki-NLP 的 OPUS-MT 系列，适用于英文到中文的机器翻译任务。`utils/translator.py` 中封装了：

```python
load_model()
translate_text(text)
```

其中 `load_model()` 使用 `st.cache_resource` 缓存 Transformers pipeline，避免模型重复加载。
