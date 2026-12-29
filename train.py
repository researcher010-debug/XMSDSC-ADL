import argparse
import json
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score

from config import Config, build_config, ABLATIONS
from preprocessing import (
    build_loaders,
    build_fold_loaders,
    scan_directory,
    stratified_split,
    kfold_indices,
    class_weights,
)
from model import build_model, count_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_device(cfg: Config) -> torch.device:
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(cfg.device)


def build_optimizer(model: nn.Module, cfg: Config):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "table" in name or "pos_embed" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    optimizer = Adam(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    scheduler = (
        CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.eta_min)
        if cfg.use_cosine
        else None
    )
    return optimizer, scheduler


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, cfg) -> Tuple[float, float]:
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if cfg.channels_last:
            images = images.to(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if cfg.grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        running_loss += loss.item() * targets.size(0)
        correct += (outputs.argmax(1) == targets).sum().item()
        total += targets.size(0)
    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(model, loader, criterion, device, cfg) -> Tuple[float, float]:
    model.eval()
    running_loss, preds, labels = 0.0, [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if cfg.channels_last:
            images = images.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        running_loss += loss.item() * targets.size(0)
        preds.append(outputs.argmax(1).cpu())
        labels.append(targets.cpu())
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    return running_loss / max(len(labels), 1), float(accuracy_score(labels, preds))


def run_training(
    cfg: Config,
    train_loader,
    val_loader,
    tag: str,
    weights: Optional[torch.Tensor] = None,
) -> Dict:
    device = get_device(cfg)
    set_seed(cfg.seed)
    model = build_model(cfg, device)
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else weights.to(device),
        label_smoothing=cfg.label_smoothing,
    )
    optimizer, scheduler = build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_acc, best_epoch = 0.0, -1
    ckpt_path = os.path.join(cfg.ckpt_dir, f"{tag}.pt")
    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, cfg
        )
        va_loss, va_acc = evaluate_epoch(model, val_loader, criterion, device, cfg)
        if scheduler is not None:
            scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg.__dict__,
                    "epoch": epoch,
                    "val_acc": va_acc,
                },
                ckpt_path,
            )
        print(
            f"[{tag}] epoch {epoch:03d}/{cfg.epochs} "
            f"train_loss {tr_loss:.4f} train_acc {tr_acc:.4f} "
            f"val_loss {va_loss:.4f} val_acc {va_acc:.4f} "
            f"lr {optimizer.param_groups[0]['lr']:.2e}",
            flush=True,
        )

    elapsed = time.time() - start
    summary = {
        "tag": tag,
        "best_val_acc": best_acc,
        "best_epoch": best_epoch,
        "params": count_parameters(model),
        "train_time_s": elapsed,
        "checkpoint": ckpt_path,
        "history": history,
    }
    with open(os.path.join(cfg.results_dir, f"{tag}_history.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_cross_validation(cfg: Config) -> Dict:
    paths, labels, _ = scan_directory(cfg.data_root, cfg.classes)
    folds = kfold_indices(labels, cfg.n_folds, cfg.seed)
    accuracies: List[float] = []
    fold_summaries = []
    for fold, (train_idx, val_idx) in enumerate(folds, start=1):
        train_loader, val_loader = build_fold_loaders(cfg, paths, labels, train_idx, val_idx)
        weights = class_weights([labels[i] for i in train_idx], cfg.num_classes)
        summary = run_training(cfg, train_loader, val_loader, f"{cfg.run_name}_fold{fold}", weights)
        accuracies.append(summary["best_val_acc"])
        fold_summaries.append({"fold": fold, "val_acc": summary["best_val_acc"]})
    result = {
        "run_name": cfg.run_name,
        "fold_accuracies": accuracies,
        "mean": float(np.mean(accuracies)),
        "std": float(np.std(accuracies, ddof=1)),
        "folds": fold_summaries,
    }
    with open(os.path.join(cfg.results_dir, f"{cfg.run_name}_cv.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def run_ablation_suite(split: str, folds: int, epochs: Optional[int]) -> Dict:
    collected = {}
    for name in ABLATIONS:
        overrides = {"n_folds": folds}
        if epochs is not None:
            overrides["epochs"] = epochs
        cfg = build_config(split=split, ablation=name, **overrides)
        cfg.dirs()
        result = run_cross_validation(cfg)
        collected[name] = result["fold_accuracies"]
        print(f"[ablation] {name} mean {result['mean']:.4f} std {result['std']:.4f}", flush=True)
    out = os.path.join(Config().results_dir, f"ablation_{split}.json")
    with open(out, "w") as f:
        json.dump(collected, f, indent=2)
    return collected


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["holdout", "cv", "ablation"], default="holdout")
    parser.add_argument("--split", choices=["80_20", "70_30"], default="80_20")
    parser.add_argument("--ablation", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    overrides = {}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.data_root is not None:
        overrides["data_root"] = args.data_root
    if args.workers is not None:
        overrides["num_workers"] = args.workers
    if args.no_amp:
        overrides["amp"] = False
    overrides["n_folds"] = args.folds

    if args.mode == "ablation":
        run_ablation_suite(args.split, args.folds, args.epochs)
        return

    cfg = build_config(split=args.split, ablation=args.ablation, **overrides)
    cfg.dirs()
    cfg.save(os.path.join(cfg.results_dir, f"{cfg.run_name}_config.json"))
    print(f"device {get_device(cfg)} | grid {cfg.grid_size} | tokens {cfg.num_tokens}", flush=True)

    if args.mode == "cv":
        run_cross_validation(cfg)
        return

    train_loader, val_loader, (_, labels, _) = build_loaders(cfg)
    weights = class_weights(labels, cfg.num_classes)
    summary = run_training(cfg, train_loader, val_loader, cfg.run_name, weights)
    print(
        f"best val_acc {summary['best_val_acc']:.4f} at epoch {summary['best_epoch']} "
        f"| params {summary['params']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
