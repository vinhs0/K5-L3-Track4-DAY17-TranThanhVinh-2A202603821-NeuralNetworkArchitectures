"""Bước 1 · Mạng nơ-ron "thô": chỉ có tensor, phép nhân ma trận và autograd.

Không nn.Linear, không optimizer, không F.cross_entropy. Bạn viết ba hàm:
  TODO-1a forward()        x -> logits
  TODO-1b cross_entropy()  logits, nhãn -> một số loss
  TODO-1c sgd_step()       cập nhật trọng số bằng tay
"""
import math
import torch
import torch.nn as nn


class RawMLP(nn.Module):
    """784 -> hidden -> 10. Trọng số là tensor thường (bọc nn.Parameter chỉ để train.py đếm và lưu)."""

    def __init__(self, hidden=64):
        super().__init__()
        # Khởi tạo He: phương sai 2/fan_in, để tín hiệu không to dần hay tắt dần qua ReLU
        self.W1 = nn.Parameter(torch.randn(784, hidden) * math.sqrt(2 / 784))
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(hidden, 10) * math.sqrt(2 / hidden))
        self.b2 = nn.Parameter(torch.zeros(10))

    def forward(self, x):
        """x: (B, 1, 28, 28) -> logits (B, 10)."""
        # TODO-1a (forward): write your code here (see README).
        # Input: B - batch size (số ảnh vào một lần), 1 - kênh màu (ảnh grayscale có 1 kênh màu), 2 số sau là dimension của ảnh
        x = x.view(x.size(0),-1) # -1 có nghĩa là lấy tích B x 1 x 28 x 28 chia cho x.size(0) - số batch
        # Nhận xét: Đây là đang "trải phẳng" => flatten một ảnh theo tích kênh màu và số bit
        x = torch.relu(x @ self.W1 + self.b1) # thực hiện: ReLU(x @ W1 + b1) với ReLU là max(0,x)
        x = x @ self.W2 + self.b2
        return x
        raise NotImplementedError("TODO-1a (forward)")


def cross_entropy(logits, y):
    """Trung bình của -log p(nhãn đúng), với p = softmax(logits).
    Gợi ý: log softmax = logits - logsumexp(logits) (ổn định số hơn là exp rồi chia)."""
    # TODO-1b (cross_entropy): write your code here (see README).
    # Input: logits sau khi chạy forward()
    lp = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    correct_log_probs = lp.gather(
        dim=1,
        index=y.unsqueeze(1)
    )
    # Step 3: Negative mean log probability
    loss = -correct_log_probs.mean()

    return loss
    raise NotImplementedError("TODO-1b (cross_entropy)")


@torch.no_grad()
def sgd_step(params, lr):
    """Sau loss.backward(): mỗi tham số đi ngược gradient một bước lr, rồi xoá gradient."""
    # TODO-1c (sgd_step): write your code here (see README).
    for param in params:

        # Step 1: Update parameter
        param -= lr * param.grad

        # Step 2: Clear gradient
        param.grad = None
    return 
    raise NotImplementedError("TODO-1c (sgd_step)")
