from dataclasses import dataclass, field, asdict
from typing import Tuple, Optional
import json
import os


@dataclass
class Config:
    data_root: str = "./data/alzheimers_multiclass"
    external_root: str = "./data/adni"
    classes: Tuple[str, ...] = (
        "MildDemented",
        "ModerateDemented",
        "NonDemented",
        "VeryMildDemented",
    )
    num_classes: int = 4
    in_chans: int = 1

    image_size: int = 256
    median_kernel: int = 3
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    use_median: bool = True
    use_normalize: bool = True
    use_clahe: bool = True

    patch_size: int = 16
    stem_channels: int = 64
    embed_dim: int = 128
    depth: int = 8
    num_heads: int = 4
    mlp_ratio: float = 4.0
    attn_drop: float = 0.0
    proj_drop: float = 0.0
    se_reduction: int = 8
    fusion_stages: Tuple[int, ...] = (2, 5, 8)

    hidden_units: int = 128
    dropout: float = 0.3
    weight_decay: float = 1e-4

    lr: float = 1e-3
    epochs: int = 50
    batch_size: int = 64
    num_workers: int = 8
    eta_min: float = 1e-6
    label_smoothing: float = 0.0
    grad_clip: float = 1.0

    test_size: float = 0.2
    n_folds: int = 10
    seed: int = 42

    device: str = "cuda"
    amp: bool = True
    channels_last: bool = False

    use_conv_stem: bool = True
    use_fusion: bool = True
    use_rpb: bool = True
    use_se: bool = True
    use_attention_clf: bool = True
    use_cosine: bool = True

    ckpt_dir: str = "./checkpoints"
    results_dir: str = "./results"
    figures_dir: str = "./figures"
    run_name: str = "xmsdsc_adl"

    @property
    def grid_size(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_tokens(self) -> int:
        return self.grid_size * self.grid_size

    def dirs(self) -> None:
        for d in (self.ckpt_dir, self.results_dir, self.figures_dir):
            os.makedirs(d, exist_ok=True)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path) as f:
            raw = json.load(f)
        raw["classes"] = tuple(raw["classes"])
        raw["fusion_stages"] = tuple(raw["fusion_stages"])
        return cls(**raw)


ABLATIONS = {
    "A1_vit_fc": dict(
        use_conv_stem=False,
        use_fusion=False,
        use_rpb=False,
        use_se=False,
        use_attention_clf=False,
        use_cosine=False,
        run_name="A1_vit_fc",
    ),
    "A2_hcvit": dict(
        use_fusion=False,
        use_rpb=False,
        use_se=False,
        use_attention_clf=False,
        use_cosine=False,
        run_name="A2_hcvit",
    ),
    "A3_fusion": dict(
        use_fusion=True,
        use_rpb=False,
        use_se=False,
        use_attention_clf=False,
        use_cosine=False,
        run_name="A3_fusion",
    ),
    "A4_rpb": dict(
        use_fusion=True,
        use_rpb=True,
        use_se=False,
        use_attention_clf=False,
        use_cosine=False,
        run_name="A4_rpb",
    ),
    "A5_se": dict(
        use_fusion=True,
        use_rpb=True,
        use_se=True,
        use_attention_clf=False,
        use_cosine=False,
        run_name="A5_se",
    ),
    "A6_attn_clf": dict(
        use_fusion=True,
        use_rpb=True,
        use_se=True,
        use_attention_clf=True,
        use_cosine=False,
        run_name="A6_attn_clf",
    ),
    "A7_full": dict(
        use_fusion=True,
        use_rpb=True,
        use_se=True,
        use_attention_clf=True,
        use_cosine=True,
        run_name="A7_full",
    ),
}

def build_config(split: str = "80_20", ablation: Optional[str] = None, **overrides) -> Config:
    cfg = Config()
    if split == "80_20":
        cfg.test_size = 0.2
    elif split == "70_30":
        cfg.test_size = 0.3
    else:
        raise ValueError(split)
    cfg.run_name = f"{cfg.run_name}_{split}"
    if ablation is not None:
        if ablation not in ABLATIONS:
            raise ValueError(ablation)
        for k, v in ABLATIONS[ablation].items():
            setattr(cfg, k, v)
        cfg.run_name = f"{ablation}_{split}"
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(k)
        setattr(cfg, k, v)
    return cfg
