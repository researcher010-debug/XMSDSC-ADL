import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


class ConvStem(nn.Module):
    def __init__(self, in_chans: int, out_channels: int):
        super().__init__()
        mid = out_channels // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_chans, mid, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class InputProjection(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.proj(x))


class PatchEmbed(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int, kernel: int):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=kernel, stride=kernel)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        h, w = x.shape[-2], x.shape[-1]
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x), h, w


class RelativePositionBias2D(nn.Module):
    def __init__(self, grid_h: int, grid_w: int, num_heads: int):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.num_heads = num_heads
        self.table = nn.Parameter(
            torch.zeros((2 * grid_h - 1) * (2 * grid_w - 1), num_heads)
        )
        coords = torch.stack(
            torch.meshgrid(torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
        ).flatten(1)
        rel = coords[:, :, None] - coords[:, None, :]
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += grid_h - 1
        rel[:, :, 1] += grid_w - 1
        rel[:, :, 0] *= 2 * grid_w - 1
        self.register_buffer("index", rel.sum(-1).to(torch.int32), persistent=False)
        nn.init.trunc_normal_(self.table, std=0.02)

    def forward(self) -> torch.Tensor:
        n = self.grid_h * self.grid_w
        bias = self.table[self.index.view(-1)].view(n, n, self.num_heads)
        return bias.permute(2, 0, 1).contiguous().unsqueeze(0)


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        grid_h: int,
        grid_w: int,
        use_rpb: bool,
        attn_drop: float,
        proj_drop: float,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rpb = RelativePositionBias2D(grid_h, grid_w, num_heads) if use_rpb else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if self.rpb is not None:
            attn = attn + self.rpb()
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out))


class SEChannelAttention(nn.Module):
    def __init__(self, dim: int, reduction: int = 8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s.unsqueeze(1)


class MLP(nn.Module):
    def __init__(self, dim: int, ratio: float, drop: float):
        super().__init__()
        hidden = int(dim * ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(F.gelu(self.fc1(x)))
        return self.drop(self.fc2(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: Config, grid_h: int, grid_w: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.embed_dim)
        self.attn = MultiHeadSelfAttention(
            cfg.embed_dim,
            cfg.num_heads,
            grid_h,
            grid_w,
            cfg.use_rpb,
            cfg.attn_drop,
            cfg.proj_drop,
        )
        self.norm2 = nn.LayerNorm(cfg.embed_dim)
        self.mlp = MLP(cfg.embed_dim, cfg.mlp_ratio, cfg.proj_drop)
        self.se = SEChannelAttention(cfg.embed_dim, cfg.se_reduction) if cfg.use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        if self.se is not None:
            x = self.se(x)
        return x


class HierarchicalFusion(nn.Module):
    def __init__(self, dim: int, num_levels: int):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(dim) for _ in range(num_levels)])
        self.proj = nn.Sequential(
            nn.Linear(dim * num_levels, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, levels: List[torch.Tensor]) -> torch.Tensor:
        feats = [norm(f) for norm, f in zip(self.norms, levels)]
        return self.norm_out(self.proj(torch.cat(feats, dim=-1)))


class HCViT(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.grid = cfg.grid_size
        if cfg.use_conv_stem:
            self.stem = ConvStem(cfg.in_chans, cfg.stem_channels)
            self.input_proj = InputProjection(cfg.stem_channels)
            self.patch_embed = PatchEmbed(cfg.stem_channels, cfg.embed_dim, cfg.patch_size // 4)
        else:
            self.stem = None
            self.input_proj = None
            self.patch_embed = PatchEmbed(cfg.in_chans, cfg.embed_dim, cfg.patch_size)
        if not cfg.use_rpb:
            self.pos_embed = nn.Parameter(torch.zeros(1, cfg.num_tokens, cfg.embed_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.pos_embed = None
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, self.grid, self.grid) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.stage_ids = tuple(sorted(set(cfg.fusion_stages)))
        self.fusion = (
            HierarchicalFusion(cfg.embed_dim, len(self.stage_ids)) if cfg.use_fusion else None
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if self.stem is not None:
            x = self.input_proj(self.stem(x))
        tokens, _, _ = self.patch_embed(x)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed
        stages: List[torch.Tensor] = []
        for i, block in enumerate(self.blocks, start=1):
            tokens = block(tokens)
            if i in self.stage_ids:
                stages.append(tokens)
        tokens = self.norm(tokens)
        if not stages:
            stages = [tokens]
        if self.fusion is not None:
            fused = self.fusion(stages)
        else:
            fused = tokens
        return fused, stages


class SpatialAttentionMap(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        c1 = max(dim // 2, 8)
        c2 = max(dim // 4, 8)
        c3 = max(dim // 8, 8)
        self.conv1 = nn.Conv2d(dim, c1, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(c3, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x), inplace=True)
        x = F.relu(self.conv2(x), inplace=True)
        x = F.relu(self.conv3(x), inplace=True)
        return torch.sigmoid(self.conv4(x))


class AttentionClassifier(nn.Module):
    def __init__(self, cfg: Config, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_units, cfg.hidden_units // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_units // 2, cfg.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class XMSDSC_ADL(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = HCViT(cfg)
        self.grid = cfg.grid_size
        self.feature_map = nn.Identity()
        if cfg.use_attention_clf:
            self.attn_mid = SpatialAttentionMap(cfg.embed_dim)
            self.attn_deep = SpatialAttentionMap(cfg.embed_dim)
            head_dim = cfg.embed_dim * 2
        else:
            self.attn_mid = None
            self.attn_deep = None
            head_dim = cfg.embed_dim
        self.head = AttentionClassifier(cfg, head_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _to_map(self, tokens: torch.Tensor) -> torch.Tensor:
        b, n, c = tokens.shape
        return tokens.transpose(1, 2).reshape(b, c, self.grid, self.grid)

    def forward_features(self, x: torch.Tensor):
        fused, stages = self.encoder(x)
        deep_map = self.feature_map(self._to_map(fused))
        mid_tokens = stages[len(stages) // 2] if len(stages) > 1 else fused
        mid_map = self._to_map(mid_tokens)
        return deep_map, mid_map

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        deep_map, mid_map = self.forward_features(x)
        if self.attn_deep is not None:
            a_deep = self.attn_deep(deep_map)
            a_mid = self.attn_mid(mid_map)
            merged = torch.cat([deep_map * a_deep, mid_map * a_mid], dim=1)
        else:
            merged = deep_map
        vec = F.adaptive_avg_pool2d(merged, 1).flatten(1)
        return self.head(vec)

    @torch.no_grad()
    def attention_maps(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        deep_map, mid_map = self.forward_features(x)
        if self.attn_deep is None:
            zeros = torch.zeros(x.shape[0], 1, self.grid, self.grid, device=x.device)
            return zeros, zeros
        return self.attn_deep(deep_map), self.attn_mid(mid_map)


def build_model(cfg: Config, device: Optional[torch.device] = None) -> XMSDSC_ADL:
    model = XMSDSC_ADL(cfg)
    if device is None:
        device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    total = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    return total / (1024 ** 2)
