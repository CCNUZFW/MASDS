"""
Causal Speech Encoder Module matching Section 3.3 and Table 5 of MASDS:
- Input projection (1200 -> 256) + LayerNorm + sinusoidal temporal positional encoding
- 4 stacked causal Transformer blocks (D=256, H=4, FFN=1024, Eq. 7 causal mask)
- Causal 1D convolution (kernel size k=3, left padding=2) + L2Norm (Eqs. 11-12)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_time_mask(seq_len: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Causal attention mask M_{i,j} = 0 for j <= i and -inf for j > i (Eq. 7)."""
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 8192):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :].to(x.dtype)


class CausalTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, bias=False, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn_out, _ = self.mha(
            x, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = self.ln1(x + self.dropout(attn_out))
        x = self.ln2(x + self.dropout(self.ffn(x)))
        return x


class CausalSpeechEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = 1200,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 4,
        d_ff: int = 1024,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.left_pad = kernel_size - 1  # causal left padding = 2 for k = 3
        self.in_proj = nn.Linear(input_dim, d_model)
        self.in_ln = nn.LayerNorm(d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model)
        self.blocks = nn.ModuleList(
            [CausalTransformerBlock(d_model, nhead, d_ff, dropout) for _ in range(num_layers)]
        )
        self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, bias=False)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: (B, T, input_dim)
            key_padding_mask: Optional boolean mask (B, T), True for padded frames.
        Returns:
            E: (B, T, D) L2-normalized causal encoder features.
        """
        h = self.pos_enc(self.in_ln(self.in_proj(x)))
        mask = causal_time_mask(h.size(1), h.device, h.dtype)
        for block in self.blocks:
            h = block(h, attn_mask=mask, key_padding_mask=key_padding_mask)

        # Causal 1D Conv (Eq. 11): left-pad by 2 frames so frame t depends only on {t-2, t-1, t}
        h_t = F.pad(h.transpose(1, 2), (self.left_pad, 0))
        h_conv = self.conv1d(h_t).transpose(1, 2)

        # L2 normalization (Eq. 12)
        e = F.normalize(h_conv, p=2, dim=-1, eps=1e-8)
        if key_padding_mask is not None:
            e = e.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return e
