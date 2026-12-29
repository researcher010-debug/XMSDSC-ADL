import os
from typing import List, Tuple, Optional, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split, StratifiedKFold

from config import Config

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def read_grayscale(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def median_denoise(img: np.ndarray, kernel: int = 3) -> np.ndarray:
    if kernel <= 1:
        return img
    if kernel % 2 == 0:
        kernel += 1
    return cv2.medianBlur(img, kernel)


def intensity_normalize(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32)
    lo = float(img.min())
    hi = float(img.max())
    if hi - lo < 1e-6:
        return np.zeros_like(img, dtype=np.uint8)
    img = (img - lo) / (hi - lo)
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def clahe_enhance(img: np.ndarray, clip: float = 2.0, grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return clahe.apply(img)


def resize_image(img: np.ndarray, size: int = 256) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    interp = cv2.INTER_AREA if img.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


def preprocess_pipeline(img: np.ndarray, cfg: Config, return_stages: bool = False):
    stages = {"original": img}
    out = img
    if cfg.use_median:
        out = median_denoise(out, cfg.median_kernel)
        stages["median"] = out
    if cfg.use_normalize:
        out = intensity_normalize(out)
        stages["normalized"] = out
    if cfg.use_clahe:
        out = clahe_enhance(out, cfg.clahe_clip, cfg.clahe_grid)
        stages["clahe"] = out
    out = resize_image(out, cfg.image_size)
    stages["resized"] = out
    if return_stages:
        return out, stages
    return out


def to_tensor(img: np.ndarray) -> torch.Tensor:
    arr = img.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0)


def scan_directory(root: str, classes: Sequence[str]) -> Tuple[List[str], List[int], List[Optional[str]]]:
    paths: List[str] = []
    labels: List[int] = []
    groups: List[Optional[str]] = []
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for dirpath, _, files in os.walk(cls_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(IMAGE_EXTS):
                    continue
                paths.append(os.path.join(dirpath, fname))
                labels.append(idx)
                rel = os.path.relpath(dirpath, cls_dir)
                groups.append(None if rel == "." else rel)
    if not paths:
        raise RuntimeError(root)
    return paths, labels, groups


class DementiaMRIDataset(Dataset):
    def __init__(self, paths: Sequence[str], labels: Sequence[int], cfg: Config, augment: bool = False):
        self.paths = list(paths)
        self.labels = list(labels)
        self.cfg = cfg
        self.augment = augment

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, img: np.ndarray) -> np.ndarray:
        if np.random.rand() < 0.5:
            img = cv2.flip(img, 1)
        if np.random.rand() < 0.3:
            angle = float(np.random.uniform(-10, 10))
            h, w = img.shape
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return img

    def __getitem__(self, index: int):
        img = read_grayscale(self.paths[index])
        img = preprocess_pipeline(img, self.cfg)
        if self.augment:
            img = self._augment(img)
        return to_tensor(img), int(self.labels[index])


def stratified_split(
    labels: Sequence[int],
    test_size: float,
    seed: int,
    group_ids: Optional[Sequence[Optional[str]]] = None,
):
    indices = np.arange(len(labels))
    labels = np.asarray(labels)
    if group_ids is None or all(g is None for g in group_ids):
        train_idx, test_idx = train_test_split(
            indices, test_size=test_size, random_state=seed, stratify=labels
        )
        return train_idx, test_idx
    groups = np.asarray([str(g) for g in group_ids])
    uniq = np.unique(groups)
    group_label = np.asarray([labels[groups == g][0] for g in uniq])
    tr_g, te_g = train_test_split(
        uniq, test_size=test_size, random_state=seed, stratify=group_label
    )
    tr_set, te_set = set(tr_g.tolist()), set(te_g.tolist())
    train_idx = indices[np.isin(groups, list(tr_set))]
    test_idx = indices[np.isin(groups, list(te_set))]
    return train_idx, test_idx


def kfold_indices(labels: Sequence[int], n_folds: int, seed: int):
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(labels)), np.asarray(labels)))


def class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels), minlength=num_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    w = counts.sum() / (num_classes * counts)
    return torch.from_numpy(w)


def build_loaders(cfg: Config, root: Optional[str] = None):
    root = root or cfg.data_root
    paths, labels, groups = scan_directory(root, cfg.classes)
    train_idx, test_idx = stratified_split(labels, cfg.test_size, cfg.seed, groups)
    train_ds = DementiaMRIDataset(
        [paths[i] for i in train_idx], [labels[i] for i in train_idx], cfg, augment=True
    )
    test_ds = DementiaMRIDataset(
        [paths[i] for i in test_idx], [labels[i] for i in test_idx], cfg, augment=False
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, test_loader, (paths, labels, groups)


def build_fold_loaders(cfg: Config, paths, labels, train_idx, val_idx):
    train_ds = DementiaMRIDataset(
        [paths[i] for i in train_idx], [labels[i] for i in train_idx], cfg, augment=True
    )
    val_ds = DementiaMRIDataset(
        [paths[i] for i in val_idx], [labels[i] for i in val_idx], cfg, augment=False
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, val_loader


def load_single_image(path: str, cfg: Config) -> torch.Tensor:
    img = read_grayscale(path)
    img = preprocess_pipeline(img, cfg)
    return to_tensor(img).unsqueeze(0)
