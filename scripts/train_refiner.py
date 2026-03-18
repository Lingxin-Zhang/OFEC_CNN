#!/usr/bin/env python3
"""
scripts/train_refiner.py

CNN Refiner 训练脚本。

用法：
    python scripts/train_refiner.py --data data/ --epochs 50 --batch-size 64

训练设计：
  - Loss:      BCEWithLogitsLoss(pos_weight=自动计算)
  - Optimizer: AdamW, lr=1e-3, weight_decay=1e-4
  - Scheduler: CosineAnnealingLR
  - 验证指标:  loss, bit accuracy, precision, recall
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from ofec.models.cnn_refiner import OFECCNNRefinerModel
from ofec.models.dataset import RefinerDataset


def compute_metrics(
    logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5
) -> dict[str, float]:
    """计算 bit 级别的 accuracy, precision, recall, F1。

    Args:
        logits: (B, 1, 32, 128) raw logits
        labels: (B, 1, 32, 128) binary labels
        threshold: sigmoid 阈值

    Returns:
        dict with accuracy, precision, recall, f1
    """
    with torch.no_grad():
        pred = (torch.sigmoid(logits) > threshold).float()
        labels_flat = labels.reshape(-1)
        pred_flat = pred.reshape(-1)

        correct = (pred_flat == labels_flat).sum().item()
        total = labels_flat.numel()
        accuracy = correct / total if total > 0 else 0.0

        tp = ((pred_flat == 1) & (labels_flat == 1)).sum().item()
        fp = ((pred_flat == 1) & (labels_flat == 0)).sum().item()
        fn = ((pred_flat == 0) & (labels_flat == 1)).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """训练一个 epoch，返回平均 loss 和 metrics。"""
    model.train()
    total_loss = 0.0
    total_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    num_batches = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        metrics = compute_metrics(logits, labels)
        for k in total_metrics:
            total_metrics[k] += metrics[k]
        num_batches += 1

    if num_batches == 0:
        return {"loss": 0.0, **total_metrics}

    avg = {"loss": total_loss / num_batches}
    for k in total_metrics:
        avg[k] = total_metrics[k] / num_batches
    return avg


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """验证，返回平均 loss 和 metrics。"""
    model.eval()
    total_loss = 0.0
    total_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    num_batches = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        logits = model(features)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        metrics = compute_metrics(logits, labels)
        for k in total_metrics:
            total_metrics[k] += metrics[k]
        num_batches += 1

    if num_batches == 0:
        return {"loss": 0.0, **total_metrics}

    avg = {"loss": total_loss / num_batches}
    for k in total_metrics:
        avg[k] = total_metrics[k] / num_batches
    return avg


def main():
    parser = argparse.ArgumentParser(description="Train CNN Refiner")
    parser.add_argument("--data", type=str, required=True,
                        help="Directory containing .npz data files")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="Fraction of data for validation")
    parser.add_argument("--hidden-channels", type=int, default=32)
    parser.add_argument("--num-res-blocks", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Sigmoid threshold for metrics")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Training device (cpu or cuda)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 收集 .npz 文件
    data_dir = Path(args.data)
    npz_files = sorted(data_dir.glob("*.npz"))
    if not npz_files:
        print(f"No .npz files found in {data_dir}")
        return
    print(f"Found {len(npz_files)} data files: {[f.name for f in npz_files]}")

    # 加载数据集
    dataset = RefinerDataset(npz_files)
    print(f"Total samples: {len(dataset)}")
    if len(dataset) == 0:
        print("No samples to train on.")
        return

    # 计算 pos_weight
    pw = dataset.pos_weight
    print(f"Computed pos_weight: {pw:.1f}")

    # 划分训练/验证集
    val_size = max(1, int(len(dataset) * args.val_ratio))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Train: {train_size}, Val: {val_size}")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    # 模型
    device = torch.device(args.device)
    model = OFECCNNRefinerModel(
        in_channels=4,
        hidden_channels=args.hidden_channels,
        num_res_blocks=args.num_res_blocks,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {total_params}")

    # 损失函数
    pos_weight_tensor = torch.tensor([pw], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    # 优化器和调度器
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    # Checkpoint 目录
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    history: list[dict] = []

    print(f"\n{'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | "
          f"{'Val Acc':>8} | {'Val Prec':>9} | {'Val Rec':>8} | {'Val F1':>7} | {'LR':>10}")
    print("-" * 85)

    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"{epoch:5d} | {train_metrics['loss']:10.4f} | {val_metrics['loss']:10.4f} | "
            f"{val_metrics['accuracy']:8.5f} | {val_metrics['precision']:9.4f} | "
            f"{val_metrics['recall']:8.4f} | {val_metrics['f1']:7.4f} | {lr:10.6f}"
        )

        record = {"epoch": epoch, "lr": lr}
        for k, v in train_metrics.items():
            record[f"train_{k}"] = v
        for k, v in val_metrics.items():
            record[f"val_{k}"] = v
        history.append(record)

        # 保存最佳模型
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            ckpt_path = ckpt_dir / "best_refiner.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": best_val_loss,
                "val_metrics": val_metrics,
                "args": vars(args),
            }, ckpt_path)
            print(f"  -> Saved best model (val_loss={best_val_loss:.4f}) to {ckpt_path}")

    # 保存最终模型
    final_path = ckpt_dir / "final_refiner.pt"
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "args": vars(args),
    }, final_path)
    print(f"\nFinal model saved to {final_path}")

    # 保存训练历史
    history_path = ckpt_dir / "train_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")

    print(f"\nBest val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
