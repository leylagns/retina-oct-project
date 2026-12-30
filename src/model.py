"""timm tabanlı model yükleyici, kayıp fonksiyonları ve Grad-CAM hedef katmanları."""
from __future__ import annotations

import os
import time
from typing import Callable, List, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import MODEL_ZOO, NUM_CLASSES, Config


# ---------------------------------------------------------------------------
# Model oluşturma
# ---------------------------------------------------------------------------
def _load_retfound(model: nn.Module, mcfg: dict) -> None:
    """RETFound (MAE, OCT üzerinde ön-eğitimli ViT-L) ağırlıklarını yükler.
    Hugging Face'te model 'gated'dir: sayfadan erişim isteyip HF_TOKEN tanımlayın."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=mcfg["hf_repo"], filename=mcfg["hf_file"], token=os.environ.get("HF_TOKEN"))
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model", ckpt)
    sd = {k: v for k, v in sd.items()
          if not k.startswith(("decoder", "mask_token", "head.")) and k not in ("norm.weight", "norm.bias")}
    msg = model.load_state_dict(sd, strict=False)
    print(f"[RETFound] eksik anahtarlar: {msg.missing_keys}")


def build_model(model_key: str, cfg: Config, num_classes: int = NUM_CLASSES,
                pretrained: Optional[bool] = None) -> nn.Module:
    mcfg = cfg.model_cfg(model_key)
    pre = (mcfg["pretrained"] and cfg.pretrained) if pretrained is None else pretrained
    kwargs = dict(num_classes=num_classes)
    if mcfg["family"] in ("vit", "swin", "convnext", "efficientnet"):
        kwargs["drop_path_rate"] = cfg.drop_path_rate
    if model_key == "retfound":
        kwargs["global_pool"] = "avg"   # RETFound ince ayarı: ortalama havuzlama + fc_norm
        model = timm.create_model(mcfg["timm_name"], pretrained=False, **kwargs)
        if pretrained is not False and cfg.pretrained:
            _load_retfound(model, mcfg)
        nn.init.trunc_normal_(model.head.weight, std=2e-5)
        return model
    return timm.create_model(mcfg["timm_name"], pretrained=pre, **kwargs)


def get_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Sınıflandırıcıdan hemen önceki gömme (embedding) vektörü — t-SNE/UMAP için."""
    return model.forward_head(model.forward_features(x), pre_logits=True)


def count_params(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def measure_speed(model: nn.Module, img_size: int, device: str, n: int = 30, bs: int = 1) -> float:
    """Tek görüntü çıkarım süresi (ms)."""
    model.eval()
    x = torch.randn(bs, 3, img_size, img_size, device=device)
    for _ in range(5):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        model(x)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n / bs * 1000


def save_checkpoint(model: nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # fp16 kaydet: Drive'da yarı yer kaplar
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}, path)


def load_checkpoint(model_key: str, cfg: Config, path: str, device: str = "cpu") -> nn.Module:
    model = build_model(model_key, cfg, pretrained=False)
    sd = torch.load(path, map_location="cpu")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.to(device).eval()


# ---------------------------------------------------------------------------
# Kayıp fonksiyonları
# ---------------------------------------------------------------------------
class FocalLoss(nn.Module):
    """Çok sınıflı Focal Loss: FL = -alpha_t (1-p_t)^gamma log(p_t)."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else None)
        self.gamma, self.ls = gamma, label_smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits.float(), dim=1)
        ce = F.nll_loss(logp, target, reduction="none")
        if self.ls > 0:
            ce = (1 - self.ls) * ce - self.ls * logp.mean(dim=1)
        pt = logp.gather(1, target[:, None]).squeeze(1).exp()
        loss = (1 - pt) ** self.gamma * ce
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def build_criterion(cfg: Config, class_weights: torch.Tensor) -> nn.Module:
    """'ce'   : düz cross-entropy (sampler ile birlikte kullanılır)
       'wce'  : sınıf frekansıyla ters orantılı ağırlıklı CE
       'focal': ağırlıklı Focal Loss"""
    if cfg.loss == "ce":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    if cfg.loss == "wce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    if cfg.loss == "focal":
        return FocalLoss(alpha=class_weights, gamma=cfg.focal_gamma, label_smoothing=cfg.label_smoothing)
    raise ValueError(cfg.loss)


# ---------------------------------------------------------------------------
# Grad-CAM için hedef katman + reshape
# ---------------------------------------------------------------------------
def _vit_reshape(model: nn.Module) -> Callable:
    n_prefix = getattr(model, "num_prefix_tokens", 1)

    def fn(t: torch.Tensor) -> torch.Tensor:
        t = t[:, n_prefix:, :]
        s = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)
    return fn


def _nhwc_reshape(t: torch.Tensor) -> torch.Tensor:
    return t.permute(0, 3, 1, 2) if t.ndim == 4 else t


def get_cam_target(model: nn.Module, model_key: str) -> Tuple[List[nn.Module], Optional[Callable]]:
    """Grad-CAM için son konvolüsyon (veya son transformer bloğu) katmanı."""
    fam = MODEL_ZOO[model_key]["family"]
    if fam == "resnet":
        return [model.layer4[-1]], None
    if fam == "densenet":
        return [model.features.denseblock4], None
    if fam == "efficientnet":
        return [model.conv_head if hasattr(model, "conv_head") else model.blocks[-1]], None
    if fam == "convnext":
        return [model.stages[-1]], None
    if fam == "mobilenet":
        return [model.blocks[-1]], None   # MobileNetV3'te conv_head havuzlamadan SONRA gelir
    if fam == "swin":
        return [model.layers[-1]], _nhwc_reshape   # timm Swin çıktısı NHWC
    if fam == "vit":
        return [model.blocks[-1].norm1], _vit_reshape(model)
    raise ValueError(fam)
