"""
Multi-Path Temporal Attention Module (Section 3.5, Eqs. 20-25) and
parameter-matched homogeneous four-dot-product control MASDS-4Dot (Section 4.5.2).

Path-specific parameter accounting (H=4, d_h=64):
- Heterogeneous MASDS:
    Additive:   4 * (64*64 + 64*64 + 64) = 33,024
    Bilinear:   4 * (64*64)              = 16,384
    Difference: 4 * 64                   =    256
    Total path-specific                  = 49,664
- Homogeneous MASDS-4Dot (rank r=16 Q^(h)/K^(h) bottleneck adapters on 3 extra dot paths):
    3 paths * 4 heads * 2 (Q,K) * (64*16 + 16*64) = 49,152 (512 params / 0.008% diff)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import causal_time_mask


class MultiPathTemporalAttention(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, dropout: float = 0.1, mode: str = "heterogeneous"):
        super().__init__()
        assert d_model % nhead == 0
        assert mode in ("heterogeneous", "4dot")
        self.d_model = d_model
        self.nhead = nhead
        self.d_h = d_model // nhead  # 64
        self.scale = math.sqrt(self.d_h)  # 8.0
        self.mode = mode

        # Shared base Q, K, V projections
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

        if mode == "heterogeneous":
            # Path 2: Additive attention per-head parameters (33,024 params)
            self.add_wq = nn.Parameter(torch.empty(nhead, self.d_h, self.d_h))
            self.add_wk = nn.Parameter(torch.empty(nhead, self.d_h, self.d_h))
            self.add_va = nn.Parameter(torch.empty(nhead, self.d_h))
            # Path 3: Bilinear attention per-head matrix (16,384 params)
            self.bilin_wb = nn.Parameter(torch.empty(nhead, self.d_h, self.d_h))
            # Path 4: Difference-based attention per-head vector (256 params)
            self.diff_wm = nn.Parameter(torch.empty(nhead, self.d_h))
        else:
            # Capacity-matched MASDS-4Dot: rank-16 Q^(h)/K^(h) bottleneck adapters for 3 extra dot paths (49,152 params)
            rank = 16
            self.q_down = nn.Parameter(torch.empty(3, nhead, self.d_h, rank))
            self.q_up = nn.Parameter(torch.empty(3, nhead, rank, self.d_h))
            self.k_down = nn.Parameter(torch.empty(3, nhead, self.d_h, rank))
            self.k_up = nn.Parameter(torch.empty(3, nhead, rank, self.d_h))

        self.beta = nn.Parameter(torch.zeros(4))
        self.attn_dropout = nn.Dropout(dropout)
        self.m4 = nn.Linear(d_model, d_model, bias=False)
        self.z_res = nn.Linear(d_model, d_model, bias=False)

    def path_specific_param_count(self) -> int:
        if self.mode == "heterogeneous":
            return sum(p.numel() for p in [self.add_wq, self.add_wk, self.add_va, self.bilin_wb, self.diff_wm])
        return sum(p.numel() for p in [self.q_down, self.q_up, self.k_down, self.k_up])

    def _masked_softmax_agg(
        self,
        scores: torch.Tensor,
        v: torch.Tensor,
        m_t: torch.Tensor,
        m_pad: torch.Tensor | None,
    ) -> torch.Tensor:
        # scores: (BC, H, T, T), v: (BC, H, T, d_h)
        s = scores + m_t.view(1, 1, scores.size(-2), scores.size(-1))
        if m_pad is not None:
            s = s + m_pad  # (BC, 1, 1, T)
        attn = F.softmax(s, dim=-1)
        attn = self.attn_dropout(attn)
        out = torch.matmul(attn, v)  # (BC, H, T, d_h)
        BC, H, T, d_h = out.shape
        return out.transpose(1, 2).reshape(BC, T, H * d_h)

    def forward(self, a: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            a: (B, T, C, D)
            key_padding_mask: Optional boolean mask (B, T), True for padded frames.
        Returns:
            o: (B, T, C, D)
        """
        B, T, C, D = a.shape
        x = a.permute(0, 2, 1, 3).reshape(B * C, T, D)  # (B*C, T, D)

        q = self.w_q(x).view(B * C, T, self.nhead, self.d_h).transpose(1, 2)  # (BC, H, T, d_h)
        k = self.w_k(x).view(B * C, T, self.nhead, self.d_h).transpose(1, 2)
        v = self.w_v(x).view(B * C, T, self.nhead, self.d_h).transpose(1, 2)

        m_t = causal_time_mask(T, a.device, a.dtype)
        m_pad = None
        if key_padding_mask is not None:
            kpm_bc = key_padding_mask.unsqueeze(1).expand(B, C, T).reshape(B * C, 1, 1, T)
            m_pad = torch.zeros_like(kpm_bc, dtype=a.dtype).masked_fill(kpm_bc, float("-inf"))

        # Path 1: Scaled dot-product attention (Eq. 20)
        s1 = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        o1 = self._masked_softmax_agg(s1, v, m_t, m_pad)

        if self.mode == "heterogeneous":
            # Path 2: Additive attention (Eq. 21)
            q_proj = torch.einsum("bhtd,hde->bhte", q, self.add_wq.transpose(-1, -2))
            k_proj = torch.einsum("bhsd,hde->bhse", k, self.add_wk.transpose(-1, -2))
            s2 = torch.einsum(
                "bhtse,he->bhts",
                torch.tanh(q_proj.unsqueeze(3) + k_proj.unsqueeze(2)),
                self.add_va,
            )
            o2 = self._masked_softmax_agg(s2, v, m_t, m_pad)

            # Path 3: Bilinear attention (Eq. 22)
            q_wb = torch.einsum("bhtd,hde->bhte", q, self.bilin_wb)
            s3 = torch.matmul(q_wb, k.transpose(-2, -1)) / self.scale
            o3 = self._masked_softmax_agg(s3, v, m_t, m_pad)

            # Path 4: Difference-based attention (Eq. 23)
            s4 = torch.einsum(
                "bhtsd,hd->bhts",
                torch.abs(q.unsqueeze(3) - k.unsqueeze(2)),
                self.diff_wm,
            )
            o4 = self._masked_softmax_agg(s4, v, m_t, m_pad)
        else:
            outs = []
            for p_idx in range(3):
                q_ad = q + torch.einsum(
                    "bhtr,hrd->bhtd",
                    torch.einsum("bhtd,hdr->bhtr", q, self.q_down[p_idx]),
                    self.q_up[p_idx],
                )
                k_ad = k + torch.einsum(
                    "bhsr,hrd->bhsd",
                    torch.einsum("bhsd,hdr->bhsr", k, self.k_down[p_idx]),
                    self.k_up[p_idx],
                )
                sp = torch.matmul(q_ad, k_ad.transpose(-2, -1)) / self.scale
                outs.append(self._masked_softmax_agg(sp, v, m_t, m_pad))
            o2, o3, o4 = outs

        # Normalized learnable path fusion (Eq. 24)
        alpha = F.softmax(self.beta, dim=0)
        o_fuse = alpha[0] * o1 + alpha[1] * o2 + alpha[2] * o3 + alpha[3] * o4

        # Output projection M4 + reshape to (B, T, C, D) + residual z(A) (Eq. 25)
        o_proj = self.m4(o_fuse).reshape(B, C, T, D).permute(0, 2, 1, 3)
        o = self.z_res(a) + o_proj
        if key_padding_mask is not None:
            o = o.masked_fill(key_padding_mask.view(B, T, 1, 1), 0.0)
        return o
