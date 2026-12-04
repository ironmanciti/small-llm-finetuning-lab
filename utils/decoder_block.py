"""실습 A20의 제공 모듈 : 소형 Decoder-only Block.

구성 :  RMSNorm,  SwiGLU,  causal_mask,  CausalSelfAttention,  DecoderBlock,  check_causality
Qwen · Llama 한 층과 같은 순서 (Pre-Norm + 잔차 연결).  RoPE와 GQA는 생략.

    x = x + attn(norm1(x), mask)     # ①
    x = x + ffn(norm2(x))            # ②
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """y = x / RMS(x) * g,   RMS(x) = sqrt(mean(x^2) + eps).  평균을 빼지 않음."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))     # g

    def forward(self, x):
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


class SwiGLU(nn.Module):
    """down( SiLU(gate(x)) * up(x) ).  Linear 3개, bias 없음."""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def causal_mask(T: int) -> torch.Tensor:
    """[T, T] 하삼각 행렬.  1 : 볼 수 있는 위치 (자기 자신과 앞 위치),  0 : 미래 위치."""
    return torch.tril(torch.ones(T, T, dtype=torch.long))


class CausalSelfAttention(nn.Module):
    """Multi-Head Self-Attention.  mask가 0인 위치의 점수를 -inf로 바꿔 가중치를 0으로 만듦."""

    def __init__(self, d: int, n_heads: int):
        super().__init__()
        assert d % n_heads == 0
        self.n_heads, self.head_dim = n_heads, d // n_heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.last_weights = None          # 마지막 forward의 Attention 가중치 [B, h, T, T]

    def forward(self, x, mask=None):
        B, T, d = x.shape
        split = lambda t: t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)   # [B, h, T, hd]
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)                  # [B, h, T, T]
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))
        weights = scores.softmax(dim=-1)
        self.last_weights = weights.detach()

        out = (weights @ v).transpose(1, 2).reshape(B, T, d)                          # [B, T, d]
        return self.o_proj(out)


class DecoderBlock(nn.Module):
    """Decoder-only Block 한 층.  입력과 출력의 shape이 같음 : [B, T, d] -> [B, T, d]."""

    def __init__(self, d: int, n_heads: int, d_ff: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(d, eps)
        self.attn = CausalSelfAttention(d, n_heads)
        self.norm2 = RMSNorm(d, eps)
        self.ffn = SwiGLU(d, d_ff)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask)   # ①
        x = x + self.ffn(self.norm2(x))          # ②
        return x


@torch.no_grad()
def check_causality(block, x, use_mask: bool = True) -> bool:
    """마지막 토큰만 바꿨을 때 앞 위치(0 ~ T-2)의 출력이 그대로인지 확인.

    True  : 앞 위치의 출력이 같음 (뒤 토큰을 보지 않음)
    False : 앞 위치의 출력이 달라짐
    """
    T = x.shape[1]
    mask = causal_mask(T) if use_mask else None
    x2 = x.clone()
    x2[:, -1] = torch.randn_like(x2[:, -1])          # 마지막 토큰의 벡터를 바꿈
    y1, y2 = block(x, mask), block(x2, mask)
    return torch.allclose(y1[:, :-1], y2[:, :-1], atol=1e-6)
