"""Transformer pipeline 演示模块。"""

from transformers import pipeline


def load_fill_mask_pipeline():
    """加载 BERT fill-mask pipeline。"""
    return pipeline("fill-mask", model="bert-base-uncased")


def load_text_generation_pipeline():
    """加载 GPT-2 text-generation pipeline。"""
    return pipeline("text-generation", model="gpt2")


def predict_mask(fill_mask_pipe, text: str, top_k: int = 5):
    """使用 BERT 对 [MASK] 位置进行 top-k 预测。"""
    return fill_mask_pipe(text, top_k=top_k)


def generate_with_gpt2(generator_pipe, prompt: str, max_new_tokens: int):
    """使用 GPT-2 根据 prompt 生成文本。"""
    return generator_pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        num_return_sequences=1,
        do_sample=False,
        pad_token_id=generator_pipe.tokenizer.eos_token_id,
    )
