"""
Duration-Balanced Permutation Invariant Training (PIT) BCE Loss + Auxiliary Slot Loss
matching Section 3.6 and Eqs. (27)-(32) of MASDS.
"""
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F


class MASDSLoss(nn.Module):
    def __init__(self, k_max: int = 4, lambda_aux: float = 0.1, use_duration_weights: bool = True, eps: float = 1.0):
        super().__init__()
        self.k_max = k_max
        self.lambda_aux = lambda_aux
        self.use_duration_weights = use_duration_weights
        self.eps = eps

    def forward(
        self,
        logits_all: torch.Tensor,
        y_ref: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Args:
            logits_all: (B, T, K_max + 2) pre-sigmoid logits.
            y_ref: (B, T, K_max) binary reference speaker activity (active tracks sorted desc in first K_act slots).
            valid_mask: Optional bool mask (B, T), True for valid (non-padded) frames.
        """
        B, T, C = logits_all.shape
        assert C == self.k_max + 2
        if valid_mask is None:
            valid_mask = torch.ones((B, T), dtype=torch.bool, device=logits_all.device)

        pit_losses = []
        aux_losses = []

        for b in range(B):
            vm = valid_mask[b]
            t_valid = int(vm.sum().item())
            if t_valid == 0:
                continue
            l_spk = logits_all[b, vm, : self.k_max]        # (T_v, K_max)
            l_aux = logits_all[b, vm, self.k_max :]        # (T_v, 2)
            ref = y_ref[b, vm, :].float()                  # (T_v, K_max)

            # Active frame count per track and K_act (Eq. 27)
            t_j = ref.sum(dim=0)                           # (K_max,)
            active_idx = [j for j in range(self.k_max) if t_j[j].item() > 0]
            inactive_idx = [j for j in range(self.k_max) if t_j[j].item() == 0]
            k_act = max(len(active_idx), 1)

            # Duration-balanced reference-track weights (Eq. 28)
            if self.use_duration_weights:
                omega = torch.ones(self.k_max, device=ref.device, dtype=ref.dtype)
                for j in active_idx:
                    omega[j] = float(t_valid) / (k_act * max(float(t_j[j].item()), self.eps))
            else:
                omega = torch.ones(self.k_max, device=ref.device, dtype=ref.dtype)

            # PIT search over permutations of active reference tracks, keeping trailing zero-padded slots fixed (Eqs. 29-30)
            perms = list(itertools.permutations(active_idx)) if active_idx else [()]
            best_loss = None
            for p_act in perms:
                perm = list(p_act) + inactive_idx
                ref_p = ref[:, perm]
                w_p = omega[perm].unsqueeze(0)  # (1, K_max)
                bce_tk = F.binary_cross_entropy_with_logits(l_spk, ref_p, reduction="none")
                loss_p = (w_p * bce_tk).sum(dim=-1).mean()
                if best_loss is None or loss_p < best_loss:
                    best_loss = loss_p
            pit_losses.append(best_loss)

            # Auxiliary non-speech & full-capacity termination labels (Eq. 31)
            spk_sum = ref.sum(dim=-1)
            y_nonspeech = (spk_sum == 0).float()
            y_fullcap = (spk_sum >= self.k_max).float()
            y_aux = torch.stack([y_nonspeech, y_fullcap], dim=-1)
            l_aux_b = F.binary_cross_entropy_with_logits(l_aux, y_aux, reduction="none").sum(dim=-1).mean()
            aux_losses.append(l_aux_b)

        pit_mean = torch.stack(pit_losses).mean()
        aux_mean = torch.stack(aux_losses).mean()
        total = pit_mean + self.lambda_aux * aux_mean  # Eq. 32
        return total, {
            "loss_total": float(total.item()),
            "loss_pit": float(pit_mean.item()),
            "loss_aux": float(aux_mean.item()),
        }
