import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import Config


class SimpleTextClassifier(nn.Module):
    def __init__(self, vocab_size=None, embedding_dim=None, hidden_size=None, num_classes=None):
        super().__init__()
        self.config = Config()
        self.vocab_size = vocab_size or self.config.vocab_size
        self.embedding_dim = embedding_dim or self.config.embedding_dim
        self.hidden_size = hidden_size or self.config.hidden_size
        self.num_classes = num_classes or self.config.num_classes

        # 词嵌入层
        self.embedding = nn.Embedding(self.vocab_size, self.embedding_dim, padding_idx=0)

        # 双向LSTM
        self.lstm = nn.LSTM(
            input_size=self.embedding_dim,
            hidden_size=self.hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size * 2, self.hidden_size),  # 双向LSTM的输出是hidden_size * 2
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(self.hidden_size, self.num_classes)
        )

    def forward(self, input_ids, attention_mask=None):
        # 获取词嵌入
        embeddings = self.embedding(input_ids)

        # 通过LSTM
        lstm_out, (hidden, cell) = self.lstm(embeddings)

        # 使用最后一个隐藏状态
        # 对于双向LSTM，我们需要连接前向和后向的最后一个隐藏状态
        hidden_forward = hidden[-2, :, :]  # 前向最后一层
        hidden_backward = hidden[-1, :, :]  # 后向最后一层
        hidden_concat = torch.cat((hidden_forward, hidden_backward), dim=1)

        # 分类
        logits = self.classifier(hidden_concat)

        return logits

    def adapt_to_task(self, support_loader, inner_lr, num_steps):
        """在支持集上快速适应新任务"""
        inner_optimizer = torch.optim.SGD(
            [p for p in self.parameters() if p.requires_grad],
            lr=inner_lr
        )

        original_params = {n: p.clone() for n, p in self.named_parameters() if p.requires_grad}

        total_loss = 0

        # 在支持集上执行几次梯度更新
        for step in range(num_steps):
            step_loss = 0
            for batch in support_loader:
                input_ids = batch['input_ids'].to(self.config.device)
                labels = batch['labels'].to(self.config.device)

                logits = self(input_ids)
                loss = F.cross_entropy(logits, labels)

                inner_optimizer.zero_grad()
                loss.backward()
                inner_optimizer.step()

                step_loss += loss.item()

            total_loss += step_loss / len(support_loader)

        return original_params, total_loss / num_steps