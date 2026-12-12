"""
MASDS End-to-End Speaker Diarization Model and Controlled Ablation Factory.
Matches Sections 3.2-3.6, Table 5, Table 8, and Table 13.
"""
import math
import torch
import torch.nn as nn
from .encoder import CausalSpeechEncoder
from .decoder import DualPathAttractorDecoder
from .multipath_attn import MultiPathTemporalAttention

VARIANT_SPECS = {
    "fseend_s1": {
        "description": "FS-EEND (Stage-1 baseline, rand. init.)",
        "use_decoder_attn": True,
        "use_direct_mapping": False,
        "multipath_mode": None,
        "use_duration_weights": True,
        "warm_start_encoder": False,
    },
    "ab_base": {
        "description": "FS-EEND (Stage-2 backbone, warm-start)",
        "use_decoder_attn": True,
        "use_direct_mapping": False,
        "multipath_mode": None,
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
    "ab_nompa": {
        "description": "MASDS without multi-path attention",
        "use_decoder_attn": True,
        "use_direct_mapping": True,
        "multipath_mode": None,
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
    "ab_4dot": {
        "description": "MASDS-4Dot (4 homogeneous dot-product paths, param-matched)",
        "use_decoder_attn": True,
        "use_direct_mapping": True,
        "multipath_mode": "4dot",
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
    "ab_nodm": {
        "description": "MASDS without direct-mapping branch",
        "use_decoder_attn": True,
        "use_direct_mapping": False,
        "multipath_mode": "heterogeneous",
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
    "ab_nodec": {
        "description": "MASDS without attention in dual-path attractor decoder",
        "use_decoder_attn": False,
        "use_direct_mapping": True,
        "multipath_mode": "heterogeneous",
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
    "ab_now": {
        "description": "MASDS without duration-balanced weighting (omega_k=1)",
        "use_decoder_attn": True,
        "use_direct_mapping": True,
        "multipath_mode": "heterogeneous",
        "use_duration_weights": False,
        "warm_start_encoder": True,
    },
    "masds_s2": {
        "description": "MASDS (full)",
        "use_decoder_attn": True,
        "use_direct_mapping": True,
        "multipath_mode": "heterogeneous",
        "use_duration_weights": True,
        "warm_start_encoder": True,
    },
}


class MASDS(nn.Module):
    def __init__(
        self,
        input_dim: int = 1200,
        d_model: int = 256,
        nhead: int = 4,
        num_encoder_layers: int = 4,
        num_decoder_blocks: int = 2,
        d_ff: int = 1024,
        k_max: int = 4,
        slot_dim: int = 64,
        dropout: float = 0.1,
        use_decoder_attn: bool = True,
        use_direct_mapping: bool = True,
        multipath_mode: str | None = "heterogeneous",
    ):
        super().__init__()
        self.k_max = k_max
        self.num_slots = k_max + 2  # C = K_max + 2 = 6
        self.encoder = CausalSpeechEncoder(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_encoder_layers,
            d_ff=d_ff,
            kernel_size=3,
            dropout=dropout,
        )
        self.decoder = DualPathAttractorDecoder(
            d_model=d_model,
            nhead=nhead,
            num_blocks=num_decoder_blocks,
            d_ff=d_ff,
            num_slots=self.num_slots,
            slot_dim=slot_dim,
            dropout=dropout,
            use_decoder_attn=use_decoder_attn,
            use_direct_mapping=use_direct_mapping,
        )
        self.multipath_attn = (
            MultiPathTemporalAttention(d_model=d_model, nhead=nhead, dropout=dropout, mode=multipath_mode)
            if multipath_mode is not None
            else None
        )
        # Slot-wise readout Linear(D -> C) applied on slot representations (Eq. 26)
        self.readout = nn.Linear(d_model, self.num_slots)
        self._init_parameters()

    def _init_parameters(self) -> None:
        # Section 3.6 module-specific initialization
        nn.init.trunc_normal_(self.decoder.pe_slot, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.decoder.w_align.weight, mean=0.0, std=0.02)

        for blk in self.decoder.blocks:
            if blk.attn_branch is not None:
                for p in blk.attn_branch.parameters():
                    if p.ndim >= 2:
                        nn.init.trunc_normal_(p, mean=0.0, std=0.02)
            if blk.direct_branch is not None:
                for lin in (blk.direct_branch.fc_down, blk.direct_branch.fc_up):
                    nn.init.xavier_uniform_(lin.weight)
                    nn.init.zeros_(lin.bias)

        if self.multipath_attn is not None:
            for name, p in self.multipath_attn.named_parameters():
                if name == "beta":
                    nn.init.zeros_(p)  # uniform softmax weights alpha_m = 0.25
                elif p.ndim >= 2:
                    nn.init.kaiming_normal_(p, nonlinearity="relu")
                else:
                    nn.init.normal_(p, mean=0.0, std=1.0 / math.sqrt(p.numel()))

        nn.init.normal_(self.readout.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.readout.bias)

    def load_stage1_encoder(self, ckpt_path: str) -> None:
        """Load ONLY input projection, 4 causal Transformer blocks, Conv1D, and L2Norm (Section 3.6)."""
        state = torch.load(ckpt_path, map_location="cpu")
        sd = state.get("model_state_dict", state.get("state_dict", state))
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(enc_sd, strict=True)
        assert not missing and not unexpected, f"Encoder load mismatch: {missing}, {unexpected}"

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, T, 1200) acoustic features.
            key_padding_mask: Optional bool mask (B, T), True for padded frames.
        Returns:
            y_spk: (B, T, K_max) speaker activity posteriors
            y_all: (B, T, C) all slot posteriors (speaker + non-speech + termination)
            logits_all: (B, T, C) pre-sigmoid logits
        """
        e = self.encoder(x, key_padding_mask=key_padding_mask)
        a = self.decoder(e, key_padding_mask=key_padding_mask)
        o = self.multipath_attn(a, key_padding_mask=key_padding_mask) if self.multipath_attn is not None else a

        # Diagonal slot-wise projection: slot c uses readout row c (Eq. 26)
        logits_all = torch.einsum("btcd,cd->btc", o, self.readout.weight) + self.readout.bias
        y_all = torch.sigmoid(logits_all)
        if key_padding_mask is not None:
            y_all = y_all.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        y_spk = y_all[:, :, : self.k_max]
        return y_spk, y_all, logits_all

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(variant: str = "masds_s2", **overrides) -> MASDS:
    if variant not in VARIANT_SPECS:
        raise ValueError(f"Unknown variant '{variant}'. Available: {list(VARIANT_SPECS)}")
    spec = VARIANT_SPECS[variant]
    cfg = dict(
        use_decoder_attn=spec["use_decoder_attn"],
        use_direct_mapping=spec["use_direct_mapping"],
        multipath_mode=spec["multipath_mode"],
    )
    cfg.update(overrides)
    return MASDS(**cfg)
