"""
MASDS Training Script implementing Algorithm 1 and Section 4.3.
Supports:
  1. Full training & epoch-end 1-4 speaker validation on LibriSpeech JSONL manifests
     produced by scripts/prepare_librispeech.py (saving best checkpoint by macro dev loss).
  2. Fast --smoke_test mode for synthetic forward/backward verification.
"""
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from masds import MASDSLoss, MixtureDataset, VARIANT_SPECS, build_model, collate_mixtures


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_lr_lambda(warmup_steps: int = 1000, total_steps: int = 10600, min_ratio: float = 0.01):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine
    return lr_lambda


def build_optimizer(model: torch.nn.Module, peak_lr: float, encoder_lr_scale: float, weight_decay: float = 1e-5):
    enc_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(p)
        else:
            other_params.append(p)
    groups = [
        {"params": enc_params, "lr": peak_lr * encoder_lr_scale},
        {"params": other_params, "lr": peak_lr},
    ]
    return Adam(groups, betas=(0.9, 0.98), eps=1e-9, weight_decay=weight_decay)


@torch.no_grad()
def evaluate_dev_macro_loss(
    model: torch.nn.Module,
    criterion: MASDSLoss,
    dev_loader: DataLoader,
    device: torch.device,
) -> tuple[float, dict[int, float]]:
    """
    Algorithm 1 epoch-end validation: evaluate PIT-BCE + L_aux loss separately on 1-4 speaker
    partitions of dev-clean and return their macro-average.
    """
    model.eval()
    per_spk_losses: dict[int, list[float]] = defaultdict(list)
    for batch in dev_loader:
        feats = batch["features"].to(device)
        labels = batch["labels"].to(device)
        valid_mask = batch["valid_mask"].to(device)
        num_spks = batch["num_speakers"].tolist()

        _, _, logits_all = model(feats, key_padding_mask=~valid_mask)
        for i, n_spk in enumerate(num_spks):
            loss_i, _ = criterion(
                logits_all[i : i + 1],
                labels[i : i + 1],
                valid_mask=valid_mask[i : i + 1],
            )
            per_spk_losses[int(n_spk)].append(float(loss_i.item()))

    cond_means = {k: sum(v) / len(v) for k, v in sorted(per_spk_losses.items()) if v}
    macro_loss = sum(cond_means.values()) / max(1, len(cond_means))
    return macro_loss, cond_means


def train_full(args: argparse.Namespace, device: torch.device) -> None:
    set_seed(args.seed)
    spec = VARIANT_SPECS[args.variant]
    model = build_model(args.variant).to(device)
    if spec["warm_start_encoder"] and args.stage1_ckpt:
        model.load_stage1_encoder(args.stage1_ckpt)

    criterion = MASDSLoss(k_max=4, lambda_aux=0.1, use_duration_weights=spec["use_duration_weights"])
    enc_scale = 0.1 if spec["warm_start_encoder"] else 1.0
    peak_lr = args.lr if args.lr is not None else (1e-5 if spec["warm_start_encoder"] else 5e-5)

    train_ds = MixtureDataset(args.train_manifests, k_max=4)
    dev_ds = MixtureDataset([args.dev_manifest], k_max=4)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_mixtures,
        drop_last=False,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mixtures,
    )

    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))
    optimizer = build_optimizer(model, peak_lr=peak_lr, encoder_lr_scale=enc_scale, weight_decay=1e-5)
    scheduler = LambdaLR(optimizer, build_lr_lambda(warmup_steps=warmup_steps, total_steps=total_steps))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"{args.variant}_seed{args.seed}_history.csv"
    best_ckpt_path = args.out_dir / f"{args.variant}_seed{args.seed}_best.pt"
    best_val_loss = float("inf")
    best_epoch = 0

    with open(log_path, "w", newline="", encoding="utf-8") as lf:
        writer = csv.writer(lf)
        writer.writerow(["epoch", "train_loss", "dev_macro_loss", "dev_1spk", "dev_2spk", "dev_3spk", "dev_4spk"])

        for epoch in range(1, args.epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                feats = batch["features"].to(device)
                labels = batch["labels"].to(device)
                valid_mask = batch["valid_mask"].to(device)

                optimizer.zero_grad()
                _, _, logits_all = model(feats, key_padding_mask=~valid_mask)
                loss, _ = criterion(logits_all, labels, valid_mask=valid_mask)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())

            train_loss = running_loss / max(1, len(train_loader))
            dev_macro, cond_means = evaluate_dev_macro_loss(model, criterion, dev_loader, device)
            writer.writerow([
                epoch,
                f"{train_loss:.6f}",
                f"{dev_macro:.6f}",
                f"{cond_means.get(1, float('nan')):.6f}",
                f"{cond_means.get(2, float('nan')):.6f}",
                f"{cond_means.get(3, float('nan')):.6f}",
                f"{cond_means.get(4, float('nan')):.6f}",
            ])
            lf.flush()

            if dev_macro < best_val_loss:
                best_val_loss = dev_macro
                best_epoch = epoch
                torch.save(
                    {
                        "variant": args.variant,
                        "seed": args.seed,
                        "epoch": epoch,
                        "dev_macro_loss": dev_macro,
                        "dev_cond_losses": cond_means,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )

            print(
                f"[Epoch {epoch:03d}/{args.epochs:03d}] train={train_loss:.4f} | "
                f"dev_macro={dev_macro:.4f} | best={best_val_loss:.4f} (ep {best_epoch})"
            )

    print(f"Training finished. Best checkpoint saved to {best_ckpt_path} (epoch {best_epoch}).")


def run_smoke_test(variant: str, seed: int, device: torch.device) -> None:
    set_seed(seed)
    spec = VARIANT_SPECS[variant]
    model = build_model(variant).to(device)
    criterion = MASDSLoss(k_max=4, lambda_aux=0.1, use_duration_weights=spec["use_duration_weights"])
    enc_scale = 0.1 if spec["warm_start_encoder"] else 1.0
    peak_lr = 1e-5 if spec["warm_start_encoder"] else 5e-5
    optimizer = build_optimizer(model, peak_lr=peak_lr, encoder_lr_scale=enc_scale)
    scheduler = LambdaLR(optimizer, build_lr_lambda(warmup_steps=10, total_steps=50))

    x = torch.randn(2, 40, 1200, device=device)
    y_ref = torch.zeros(2, 40, 4, device=device)
    y_ref[:, 0:30, 0] = 1.0
    y_ref[:, 10:15, 1] = 1.0
    y_ref[1, 25:32, 2] = 1.0
    valid_mask = torch.ones(2, 40, dtype=torch.bool, device=device)
    valid_mask[1, 35:] = False

    model.train()
    optimizer.zero_grad()
    y_spk, _, logits_all = model(x, key_padding_mask=~valid_mask)
    loss, stats = criterion(logits_all, y_ref, valid_mask=valid_mask)
    loss.backward()
    optimizer.step()
    scheduler.step()

    print(
        f"[SMOKE OK] variant={variant} ({spec['description']}) | "
        f"params={model.count_parameters():,} ({model.count_parameters()/1e6:.2f}M) | "
        f"y_spk={tuple(y_spk.shape)} | loss={stats['loss_total']:.4f} "
        f"(pit={stats['loss_pit']:.4f}, aux={stats['loss_aux']:.4f})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Train MASDS or controlled ablation variants (Algorithm 1).")
    ap.add_argument("--variant", type=str, default="masds_s2", choices=list(VARIANT_SPECS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage1_ckpt", type=str, default=None, help="Path to fs_eend_libri_1to4spk_ep100.pt")
    ap.add_argument("--train_manifests", type=Path, nargs="+", default=None, help="Training JSONL manifest(s).")
    ap.add_argument("--dev_manifest", type=Path, default=None, help="Development JSONL manifest (dev-clean).")
    ap.add_argument("--out_dir", type=Path, default=Path("outputs"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--smoke_test", action="store_true", help="Run a single-step synthetic forward/backward check.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke_test:
        run_smoke_test(args.variant, args.seed, device)
        return

    if not args.train_manifests or not args.dev_manifest:
        ap.error("--train_manifests and --dev_manifest are required unless --smoke_test is set.")
    train_full(args, device)


if __name__ == "__main__":
    main()
