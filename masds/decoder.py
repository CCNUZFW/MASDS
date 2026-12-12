"""
Dual-Path Attractor Decoder Module matching Section 3.4 and Table 5 of MASDS:
- Replicates encoder output E across C = K_max + 2 candidate slots
- Concatenates learnable PE_slot (C x D_slot) and projects via W_align ((D + D_slot) -> D)
- 2 stacked Dual-Path Decoder blocks fusing:
    (1) Attention Decoding Branch: Linear -> Temporal Causal Masked Self-Attention -> Cross-Attractor Self-Attention -> FFN
    (2) Feature Direct-Mapping Branch: FC_down (D -> D/2) -> ReLU -> FC_up (D/2 -> D)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoder import causal_time_mask


class AttentionDecodingBranch(nn.Module):
    def __init__(self, d_model: int = 256, nhead: int = 4, d_ff: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.in_lin = nn.Linear(d_model, d_model, bias=False)
        self.time_mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, bias=False, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.slot_mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, bias=False, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, e_c: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, C, D = e_c.shape
        e_lr = self.in_lin(e_c)

        # Temporal causal masked self-attention on (B*C, T, D) (Eq. 16)
        x_time = e_lr.permute(0, 2, 1, 3).reshape(B * C, T, D)
        t_mask = causal_time_mask(T, e_c.device, e_c.dtype)
        kpm_bc = None
        if key_padding_mask is not None:
            kpm_bc = key_padding_mask.unsqueeze(1).expand(B, C, T).reshape(B * C, T)
        t_out, _ = self.time_mha(x_time, x_time, x_time, attn_mask=t_mask, key_padding_mask=kpm_bc, need_weights=False)
        e_sa = self.ln1(x_time + self.dropout(t_out)).reshape(B, C, T, D).permute(0, 2, 1, 3)

        # Cross-attractor self-attention on (B*T, C, D) without temporal mask (Eq. 17)
        x_slot = e_sa.reshape(B * T, C, D)
        s_out, _ = self.slot_mha(x_slot, x_slot, x_slot, need_weights=False)
        e_csa = self.ln2(x_slot + self.dropout(s_out)).reshape(B, T, C, D)

        # Position-wise FeedForward D -> D
        out = self.ln3(e_csa + self.dropout(self.ffn(e_csa)))
        return out


class FeatureDirectMappingBranch(nn.Module):
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.fc_down = nn.Linear(d_model, d_model // 2)
        self.fc_up = nn.Linear(d_model // 2, d_model)

    def forward(self, e_c: torch.Tensor) -> torch.Tensor:
        return self.fc_up(F.relu(self.fc_down(e_c)))


class DualPathDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        use_decoder_attn: bool = True,
        use_direct_mapping: bool = True,
    ):
        super().__init__()
        assert use_decoder_attn or use_direct_mapping, "At least one decoder branch must be enabled."
        self.attn_branch = AttentionDecodingBranch(d_model, nhead, d_ff, dropout) if use_decoder_attn else None
        self.direct_branch = FeatureDirectMappingBranch(d_model) if use_direct_mapping else None

    def forward(self, e_c: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.attn_branch is not None and self.direct_branch is not None:
            return self.attn_branch(e_c, key_padding_mask) + self.direct_branch(e_c)
        if self.attn_branch is not None:
            return self.attn_branch(e_c, key_padding_mask)
        return self.direct_branch(e_c)


class DualPathAttractorDecoder(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 4,
        num_blocks: int = 2,
        d_ff: int = 1024,
        num_slots: int = 6,
        slot_dim: int = 64,
        dropout: float = 0.1,
        use_decoder_attn: bool = True,
        use_direct_mapping: bool = True,
    ):
        super().__init__()
        self.num_slots = num_slots
        self.pe_slot = nn.Parameter(torch.empty(num_slots, slot_dim))
        self.w_align = nn.Linear(d_model + slot_dim, d_model, bias=False)
        self.blocks = nn.ModuleList(
            [
                DualPathDecoderBlock(
                    d_model=d_model,
                    nhead=nhead,
                    d_ff=d_ff,
                    dropout=dropout,
                    use_decoder_attn=use_decoder_attn,
                    use_direct_mapping=use_direct_mapping,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, e: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = e.shape
        # Eqs. 13-14: replicate across C slots, broadcast PE_slot, concatenate, align to D
        e_s = e.unsqueeze(2).expand(B, T, self.num_slots, D)
        pe = self.pe_slot.view(1, 1, self.num_slots, -1).expand(B, T, self.num_slots, -1)
        h = self.w_align(torch.cat([e_s, pe], dim=-1))
        for block in self.blocks:
            h = block(h, key_padding_mask=key_padding_mask)
        if key_padding_mask is not None:
            h = h.masked_fill(key_padding_mask.view(B, T, 1, 1), 0.0)
        return h
