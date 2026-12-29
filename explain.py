import argparse
import os
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config
from preprocessing import load_single_image, read_grayscale, preprocess_pipeline
from evaluate import load_checkpoint


class BaseCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self.handles = [
            target_layer.register_forward_hook(self._forward_hook),
            target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module, inputs, output):
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def _weights(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _combine(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        weights = self._weights(activations, gradients)
        return (weights * activations).sum(dim=1, keepdim=True)

    def __call__(self, image: torch.Tensor, class_index: Optional[int] = None) -> Dict:
        image = image.requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(image)
            if class_index is None:
                class_index = int(logits.argmax(dim=1).item())
            score = logits[:, class_index].sum()
            score.backward()

        activations = self.activations.detach().float()
        gradients = self.gradients.detach().float()
        cam = self._combine(activations, gradients)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=(image.shape[-2], image.shape[-1]), mode="bilinear", align_corners=False
        )
        cam = cam[0, 0]
        cam_min, cam_max = cam.min(), cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)
        probs = torch.softmax(logits.detach().float(), dim=1)[0]
        return {
            "cam": cam.cpu().numpy(),
            "class_index": class_index,
            "probability": float(probs[class_index].item()),
            "probabilities": probs.cpu().numpy(),
        }


class GradCAMPlusPlus(BaseCAM):
    def _weights(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        grad2 = gradients.pow(2)
        grad3 = grad2 * gradients
        sum_act = activations.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad2 + sum_act * grad3
        denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
        alpha = grad2 / denom
        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3), keepdim=True)
        return weights


class XGradCAM(BaseCAM):
    def _weights(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        norm = activations.sum(dim=(2, 3), keepdim=True) + 1e-8
        return (gradients * activations / norm).sum(dim=(2, 3), keepdim=True)


class LayerCAM(BaseCAM):
    def _weights(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        return F.relu(gradients)

    def _combine(self, activations: torch.Tensor, gradients: torch.Tensor) -> torch.Tensor:
        weighted = self._weights(activations, gradients) * activations
        return weighted.sum(dim=1, keepdim=True)


CAM_REGISTRY = {
    "gradcam++": GradCAMPlusPlus,
    "xgradcam": XGradCAM,
    "layercam": LayerCAM,
}


def overlay_heatmap(gray: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    blended = (1.0 - alpha) * base + alpha * heat
    return np.clip(blended, 0.0, 1.0)


def explain_images(
    checkpoint: str,
    image_paths: Sequence[str],
    methods: Sequence[str] = ("xgradcam", "layercam", "gradcam++"),
    out_path: Optional[str] = None,
    class_index: Optional[int] = None,
) -> Dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint(checkpoint, device)
    cfg.dirs()
    target_layer = model.feature_map

    rows = len(image_paths)
    cols = 1 + len(methods)
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.0 * rows), squeeze=False)
    records: List[Dict] = []

    for r, path in enumerate(image_paths):
        raw = preprocess_pipeline(read_grayscale(path), cfg)
        tensor = load_single_image(path, cfg).to(device)
        axes[r][0].imshow(raw, cmap="gray")
        axes[r][0].set_ylabel(os.path.basename(path), fontsize=7)
        axes[r][0].set_xticks([])
        axes[r][0].set_yticks([])
        if r == 0:
            axes[r][0].set_title("Original MRI", fontsize=10)

        for c, method in enumerate(methods, start=1):
            cam_cls = CAM_REGISTRY[method]
            cam_obj = cam_cls(model, target_layer)
            result = cam_obj(tensor.clone(), class_index)
            cam_obj.remove()
            axes[r][c].imshow(overlay_heatmap(raw, result["cam"]))
            axes[r][c].set_xticks([])
            axes[r][c].set_yticks([])
            if r == 0:
                axes[r][c].set_title(method, fontsize=10)
            records.append(
                {
                    "image": path,
                    "method": method,
                    "predicted_class": cfg.classes[result["class_index"]],
                    "probability": result["probability"],
                }
            )

    fig.tight_layout()
    out_path = out_path or os.path.join(cfg.figures_dir, "cam_comparison.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"saved {out_path}", flush=True)
    for rec in records:
        print(
            f"{os.path.basename(rec['image'])} | {rec['method']} | "
            f"{rec['predicted_class']} ({rec['probability']:.4f})",
            flush=True,
        )
    return {"figure": out_path, "records": records}


def sample_images(data_root: str, classes: Sequence[str], per_class: int = 1) -> List[str]:
    selected: List[str] = []
    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        if not os.path.isdir(cls_dir):
            continue
        found = 0
        for dirpath, _, files in os.walk(cls_dir):
            for fname in sorted(files):
                if fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")):
                    selected.append(os.path.join(dirpath, fname))
                    found += 1
                    if found >= per_class:
                        break
            if found >= per_class:
                break
    return selected


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", nargs="*", default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--per-class", type=int, default=1)
    parser.add_argument(
        "--methods", nargs="*", default=["xgradcam", "layercam", "gradcam++"]
    )
    parser.add_argument("--class-index", type=int, default=None)
    parser.add_argument("--out", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    images = args.images
    if not images:
        root = args.data_root or Config().data_root
        images = sample_images(root, Config().classes, args.per_class)
    if not images:
        raise RuntimeError("no images")
    explain_images(args.checkpoint, images, args.methods, args.out, args.class_index)


if __name__ == "__main__":
    main()
