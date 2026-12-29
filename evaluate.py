import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from config import Config
from preprocessing import build_loaders, scan_directory, DementiaMRIDataset
from model import build_model, count_parameters, model_size_mb

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None


def load_checkpoint(path: str, device: torch.device) -> Tuple[nn.Module, Config]:
    blob = torch.load(path, map_location=device, weights_only=False)
    raw = dict(blob["config"])
    raw["classes"] = tuple(raw["classes"])
    raw["fusion_stages"] = tuple(raw["fusion_stages"])
    cfg = Config(**raw)
    model = build_model(cfg, device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def collect_predictions(model, loader, device, cfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    probs, labels = [], []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        if cfg.channels_last:
            images = images.to(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, enabled=cfg.amp and device.type == "cuda"):
            logits = model(images)
        probs.append(torch.softmax(logits.float(), dim=1).cpu())
        labels.append(targets)
    probs = torch.cat(probs).numpy()
    labels = torch.cat(labels).numpy()
    return probs.argmax(1), labels, probs


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, num_classes: int) -> Dict:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    mcc = float(matthews_corrcoef(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": acc * 100,
        "precision": float(p_macro) * 100,
        "recall": float(r_macro) * 100,
        "f1_score": float(f_macro) * 100,
        "auc": auc * 100,
        "mcc": mcc * 100,
        "error_rate": (1.0 - acc) * 100,
    }


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray, classes: Sequence[str]) -> List[Dict]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )
    rows = []
    for idx, name in enumerate(classes):
        binary_true = (y_true == idx).astype(int)
        try:
            auc = float(roc_auc_score(binary_true, y_prob[:, idx])) * 100
        except ValueError:
            auc = float("nan")
        mask_pred = (y_pred == idx).astype(int)
        rows.append(
            {
                "class": name,
                "accuracy": float(accuracy_score(binary_true, mask_pred)) * 100,
                "precision": float(precision[idx]) * 100,
                "recall": float(recall[idx]) * 100,
                "f1_score": float(f1[idx]) * 100,
                "auc": auc,
                "mcc": float(matthews_corrcoef(binary_true, mask_pred)) * 100,
                "support": int(support[idx]),
            }
        )
    return rows


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, classes: Sequence[str], path: str) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=11,
            )
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return cm


def confidence_interval(values: Sequence[float], confidence: float = 0.95) -> Dict:
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    mean = float(arr.mean())
    if n < 2:
        return {"mean": mean, "std": 0.0, "ci_low": mean, "ci_high": mean}
    std = float(arr.std(ddof=1))
    sem = std / np.sqrt(n)
    margin = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1) * sem)
    return {
        "mean": mean,
        "std": std,
        "ci_low": mean - margin,
        "ci_high": mean + margin,
    }


def wilcoxon_against_proposed(results: Dict[str, Sequence[float]], proposed_key: str = "A7_full") -> List[Dict]:
    if proposed_key not in results:
        raise KeyError(proposed_key)
    base = np.asarray(results[proposed_key], dtype=np.float64)
    rows = []
    for name, values in results.items():
        if name == proposed_key:
            continue
        other = np.asarray(values, dtype=np.float64)
        n = min(base.size, other.size)
        statistic, pvalue = stats.wilcoxon(base[:n], other[:n])
        rows.append(
            {
                "comparison": f"{proposed_key} vs {name}",
                "w_statistic": float(statistic),
                "p_value": float(pvalue),
                "significant": bool(pvalue < 0.05),
                "mean_proposed": float(base[:n].mean()) * 100,
                "mean_other": float(other[:n].mean()) * 100,
            }
        )
    return rows


@torch.no_grad()
def measure_latency(model, cfg: Config, device: torch.device, runs: int = 200, warmup: int = 50) -> Dict:
    model.eval()
    dummy = torch.randn(1, cfg.in_chans, cfg.image_size, cfg.image_size, device=device)
    if cfg.channels_last:
        dummy = dummy.to(memory_format=torch.channels_last)
    for _ in range(warmup):
        model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        timings = np.zeros(runs, dtype=np.float64)
        for i in range(runs):
            starter.record()
            model(dummy)
            ender.record()
            torch.cuda.synchronize()
            timings[i] = starter.elapsed_time(ender)
        peak_mem = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        import time

        timings = np.zeros(runs, dtype=np.float64)
        for i in range(runs):
            t0 = time.perf_counter()
            model(dummy)
            timings[i] = (time.perf_counter() - t0) * 1000.0
        peak_mem = float("nan")

    flops = float("nan")
    if thop_profile is not None:
        macs, _ = thop_profile(model, inputs=(dummy,), verbose=False)
        flops = 2.0 * float(macs) / 1e9

    return {
        "latency_ms": float(timings.mean()),
        "latency_std_ms": float(timings.std(ddof=1)) if runs > 1 else 0.0,
        "flops_g": flops,
        "gpu_memory_gb": float(peak_mem),
        "model_size_mb": model_size_mb(model),
        "parameters": count_parameters(model),
    }


def evaluate_checkpoint(ckpt: str, data_root: Optional[str] = None, prefix: Optional[str] = None) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(ckpt, device)
    if data_root is not None:
        cfg.data_root = data_root
    cfg.dirs()
    tag = prefix or os.path.splitext(os.path.basename(ckpt))[0]

    train_loader, test_loader, _ = build_loaders(cfg)

    report = {"checkpoint": ckpt, "tag": tag, "phases": {}}
    for phase, loader in (("train", train_loader), ("test", test_loader)):
        y_pred, y_true, y_prob = collect_predictions(model, loader, device, cfg)
        overall = compute_metrics(y_true, y_pred, y_prob, cfg.num_classes)
        per_class = per_class_metrics(y_true, y_pred, y_prob, cfg.classes)
        cm_path = os.path.join(cfg.figures_dir, f"{tag}_{phase}_confusion.png")
        cm = plot_confusion_matrix(y_true, y_pred, cfg.classes, cm_path)
        report["phases"][phase] = {
            "overall": overall,
            "per_class": per_class,
            "confusion_matrix": cm.tolist(),
            "confusion_figure": cm_path,
            "report": classification_report(
                y_true, y_pred, target_names=list(cfg.classes), zero_division=0, digits=4
            ),
        }

    report["complexity"] = measure_latency(model, cfg, device)
    out = os.path.join(cfg.results_dir, f"{tag}_evaluation.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)

    test_overall = report["phases"]["test"]["overall"]
    print(
        f"[{tag}] test accuracy {test_overall['accuracy']:.2f} "
        f"precision {test_overall['precision']:.2f} "
        f"recall {test_overall['recall']:.2f} "
        f"f1 {test_overall['f1_score']:.2f} "
        f"auc {test_overall['auc']:.2f} "
        f"mcc {test_overall['mcc']:.2f}",
        flush=True,
    )
    print(
        f"[{tag}] latency {report['complexity']['latency_ms']:.2f} ms "
        f"flops {report['complexity']['flops_g']:.2f} G "
        f"memory {report['complexity']['gpu_memory_gb']:.2f} GB "
        f"size {report['complexity']['model_size_mb']:.2f} MB",
        flush=True,
    )
    return report


def statistical_report(cv_json: Optional[str], ablation_json: Optional[str], results_dir: str) -> Dict:
    out: Dict = {}
    if cv_json is not None:
        with open(cv_json) as f:
            cv = json.load(f)
        accs = [a * 100 for a in cv["fold_accuracies"]]
        out["cross_validation"] = {
            "fold_accuracies": accs,
            "summary": confidence_interval(accs),
        }
    if ablation_json is not None:
        with open(ablation_json) as f:
            ablation = json.load(f)
        out["wilcoxon"] = wilcoxon_against_proposed(ablation)
        out["ablation_summary"] = {
            name: confidence_interval([v * 100 for v in vals]) for name, vals in ablation.items()
        }
    path = os.path.join(results_dir, "statistical_report.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--cv-json", default=None)
    parser.add_argument("--ablation-json", default=None)
    parser.add_argument("--results-dir", default=Config().results_dir)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.checkpoint is not None:
        evaluate_checkpoint(args.checkpoint, args.data_root, args.prefix)
    if args.cv_json is not None or args.ablation_json is not None:
        os.makedirs(args.results_dir, exist_ok=True)
        statistical_report(args.cv_json, args.ablation_json, args.results_dir)


if __name__ == "__main__":
    main()
