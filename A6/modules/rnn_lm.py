"""字符级 RNN Language Model 模块。"""

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn


class CharRNNLM(nn.Module):
    """使用 torch.nn.RNN 实现的简单字符级语言模型。"""

    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        """初始化字符嵌入层、RNN 层和输出层。"""
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.RNN(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None):
        """执行前向传播，并返回每个时间步的字符预测 logits。"""
        embedded = self.embedding(x)
        output, hidden = self.rnn(embedded, hidden)
        logits = self.fc(output)
        return logits, hidden


def build_char_mappings(text: str) -> Tuple[Dict[str, int], Dict[int, str]]:
    """根据训练文本自动生成 char2idx 和 idx2char 映射。"""
    chars = sorted(set(text))
    char2idx = {char: idx for idx, char in enumerate(chars)}
    idx2char = {idx: char for char, idx in char2idx.items()}
    return char2idx, idx2char


def encode_text(text: str, char2idx: Dict[str, int]) -> List[int]:
    """将文本转换为字符 id 序列。"""
    return [char2idx[char] for char in text if char in char2idx]


def train_char_rnn_lm(
    text: str,
    hidden_size: int,
    epochs: int,
    learning_rate: float,
    max_chars: int = 1000,
) -> Tuple[CharRNNLM, Dict[str, int], Dict[int, str], List[float]]:
    """训练一个简单字符级 RNN-LM，并返回模型、词表映射和 loss 列表。"""
    torch.set_num_threads(1)

    train_text = text[:max_chars]
    char2idx, idx2char = build_char_mappings(train_text)
    encoded = encode_text(train_text, char2idx)

    x = torch.tensor(encoded[:-1], dtype=torch.long).unsqueeze(0)
    y = torch.tensor(encoded[1:], dtype=torch.long)

    model = CharRNNLM(vocab_size=len(char2idx), hidden_size=hidden_size)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    losses: List[float] = []
    model.train()

    for _ in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(x)
        loss = criterion(logits.squeeze(0), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    return model, char2idx, idx2char, losses


def generate_text(
    model: CharRNNLM,
    seed: str,
    char2idx: Dict[str, int],
    idx2char: Dict[int, str],
    length: int = 50,
) -> str:
    """使用训练好的字符级 RNN-LM 基于 seed 贪心生成指定长度文本。"""
    model.eval()

    valid_seed = "".join(char for char in seed if char in char2idx)
    if not valid_seed:
        valid_seed = idx2char[0]

    generated = valid_seed
    input_ids = torch.tensor(encode_text(valid_seed, char2idx), dtype=torch.long).unsqueeze(0)

    with torch.no_grad():
        logits, hidden = model(input_ids)
        next_id = int(torch.argmax(logits[0, -1]).item())

        for _ in range(length):
            next_char = idx2char[next_id]
            generated += next_char

            current_input = torch.tensor([[next_id]], dtype=torch.long)
            logits, hidden = model(current_input, hidden)
            next_id = int(torch.argmax(logits[0, -1]).item())

    return generated
