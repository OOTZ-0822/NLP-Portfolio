# deep_semantic_analysis

## 1. 项目简介

“深层语义分析平台”是一个面向 NLP 课程实验与课堂展示的 Streamlit Web 项目。平台围绕深层语义理解中的四个核心主题展开：词义消歧、BERT 上下文向量、语义角色标注和依存关系辅助分析。

项目路径：

```bash
D:\NLP\A4
```

## 2. 功能说明

- 词义消歧 WSD：使用 NLTK Lesk 算法分析目标词在上下文中的 WordNet 词义。
- BERT Contextual Embedding：使用 `bert-base-uncased` 提取目标词上下文向量。
- 动态词义对比：计算同一目标词在两个句子中的上下文向量余弦相似度。
- 语义角色标注 SRL：基于 spaCy dependency parsing 使用启发式规则抽取 Predicate、A0、A1、AM-LOC、AM-TMP。
- 依存关系图：使用 spaCy displaCy 渲染 Dependency Graph，帮助观察谓词与论元结构。

## 3. 技术栈

- Python 3.10+
- Streamlit
- NLTK
- spaCy
- transformers
- torch
- pandas
- numpy
- scikit-learn

## 4. 安装方法

建议在虚拟环境中安装依赖：

```bash
cd D:\NLP\A4
pip install -r requirements.txt
```

程序首次运行时会自动处理以下资源：

- NLTK `wordnet`
- NLTK `omw-1.4`
- spaCy `en_core_web_sm`
- transformers `bert-base-uncased`

如果网络较慢，首次下载模型可能需要等待一段时间。

## 5. 运行方法

```bash
cd D:\NLP\A4
streamlit run app.py
```

浏览器打开 Streamlit 提供的本地地址后，即可进入“深层语义分析平台”。

## 6. WSD 简介

WSD 即 Word Sense Disambiguation，中文常译为“词义消歧”。自然语言中，一个词往往有多个含义，例如 `bank` 既可以表示“银行”，也可以表示“河岸”。WSD 的目标是根据上下文判断目标词当前使用的是哪一个具体词义。

## 7. Lesk 算法简介

Lesk 算法是一种经典的词义消歧方法。它的基本思想是：如果某个候选词义的词典释义与句子上下文拥有更多重叠词，那么这个候选词义更可能是正确词义。

本项目使用 `nltk.wsd.lesk`，并展示：

- Synset
- Definition
- Examples

这有助于学生理解传统词典知识如何参与语义分析。

## 8. BERT Contextual Embedding 简介

BERT 是一种基于 Transformer 的预训练语言模型。与传统静态词向量不同，BERT 会根据整句话动态生成词向量。因此，同一个词在不同句子中的向量表示可能不同。

例如：

- `I went to the bank to deposit my money.`
- `I sat by the river bank.`

两个句子都包含 `bank`，但上下文语义不同。平台会提取两个 `bank` 的 BERT 上下文向量，并计算余弦相似度，用于展示 Dynamic Word Meaning。

## 9. SRL 简介

SRL 即 Semantic Role Labeling，中文常译为“语义角色标注”。它关注句子中“谁对谁做了什么，在什么时间和地点发生”等 Predicate-Argument Structure。

本项目使用轻量启发式规则近似实现 SRL：

- ROOT / VERB -> Predicate
- nsubj -> A0，表示施事者
- dobj -> A1，表示受事者
- prep + pobj -> AM-LOC，表示地点状语
- DATE / TIME 实体 -> AM-TMP，表示时间状语

这种实现不训练复杂模型，更适合课程实验中讲解依存句法与语义角色之间的关系。

## 10. Dependency Parsing 简介

Dependency Parsing 即依存句法分析，用于描述词与词之间的句法依赖关系。例如，动词通常是句子核心，主语和宾语会依附于动词。

在本项目中，依存分析用于辅助识别：

- 谓词 Predicate
- 施事者 A0
- 受事者 A1
- 地点 AM-LOC
- 时间 AM-TMP

页面底部的 Dependency Graph 可以直观看到 `nsubj`、`dobj`、`prep`、`pobj` 等关系，适合用于 NLP 教学展示。
