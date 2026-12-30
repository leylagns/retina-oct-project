"""Proje genel ayarları ve model havuzu (model zoo)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import List, Optional

# OCTDL sınıfları (labels.csv içindeki 'disease' sütunuyla aynı kodlar)
CLASSES: List[str] = ["AMD", "DME", "ERM", "NO", "RAO", "RVO", "VID"]
# Grafiklerde görünecek isimler
CLASS_DISPLAY = {"AMD": "AMD", "DME": "DME", "ERM": "ERM", "NO": "Normal",
                 "RAO": "RAO", "RVO": "RVO", "VID": "VID"}
NUM_CLASSES = len(CLASSES)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# ---------------------------------------------------------------------------
# Model havuzu. Anahtar = projede kullanılan kısa isim.
#   timm_name : timm.create_model adı (pretrained etiketiyle)
#   family    : Grad-CAM hedef katmanı ve reshape seçimi için
#   img_size  : giriş çözünürlüğü
#   lr, batch_size : modele özel eğitim ayarı (Config'teki varsayılanı ezer)
# ---------------------------------------------------------------------------
MODEL_ZOO = {
    # --- Baseline CNN'ler (tıbbi görüntülemede standart, Grad-CAM ile çok uyumlu)
    "resnet50":        dict(timm_name="resnet50.a1_in1k", family="resnet", img_size=224, lr=1e-4, batch_size=32),
    "densenet121":     dict(timm_name="densenet121.tv_in1k", family="densenet", img_size=224, lr=1e-4, batch_size=32),
    # --- Hafif / hızlı
    "mobilenetv3":     dict(timm_name="mobilenetv3_large_100.ra_in1k", family="mobilenet", img_size=224, lr=3e-4, batch_size=32),
    "efficientnet_b0": dict(timm_name="efficientnet_b0.ra_in1k", family="efficientnet", img_size=224, lr=2e-4, batch_size=32),
    # --- Yüksek performans CNN
    "efficientnet_b3": dict(timm_name="efficientnet_b3.ra2_in1k", family="efficientnet", img_size=288, lr=2e-4, batch_size=24),
    "convnext_tiny":   dict(timm_name="convnext_tiny.fb_in22k_ft_in1k", family="convnext", img_size=224, lr=1e-4, batch_size=32),
    # --- Transformer tabanlı
    "swin_tiny":       dict(timm_name="swin_tiny_patch4_window7_224.ms_in1k", family="swin", img_size=224, lr=5e-5, batch_size=32),
    "vit_small":       dict(timm_name="vit_small_patch16_224.augreg_in21k_ft_in1k", family="vit", img_size=224, lr=5e-5, batch_size=32),
    # --- OCT üzerinde önceden eğitilmiş temel model (Hugging Face erişim onayı + HF_TOKEN gerekir)
    "retfound":        dict(timm_name="vit_large_patch16_224", family="vit", img_size=224, lr=3e-5, batch_size=16, low_vram_batch=4,
                            pretrained=False, hf_repo="YukunZhou/RETFound_mae_natureOCT",
                            hf_file="RETFound_mae_natureOCT.pth"),
}

DEFAULT_MODELS = ["resnet50", "densenet121", "mobilenetv3", "efficientnet_b0",
                  "efficientnet_b3", "convnext_tiny", "swin_tiny", "vit_small"]


@dataclass
class Config:
    # Yollar
    data_root: str = "data/OCTDL"          # klasörler: AMD/, DME/, ... + labels.csv
    labels_csv: Optional[str] = None       # None -> data_root altında otomatik aranır
    output_dir: str = "outputs"

    # Veri bölme
    n_folds: int = 5                       # hasta bazlı StratifiedGroupKFold
    inner_val_splits: int = 6              # kalan %80'den ~%13-15'lik doğrulama (hasta bazlı)
    folds_to_run: Optional[List[int]] = None  # None -> hepsi
    seed: int = 42

    # Ön işleme
    clahe: bool = True
    clahe_clip: float = 2.0
    pad_to_square: bool = False            # True: en-boy oranını koru, siyah dolgu
    speckle_aug: bool = True

    # Eğitim
    epochs: int = 40
    patience: int = 8                      # val Macro-F1 iyileşmezse dur
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-2
    warmup_epochs: int = 1
    scheduler: str = "cosine"              # 'cosine' | 'plateau'
    loss: str = "wce"                      # 'ce' | 'wce' | 'focal'
    focal_gamma: float = 2.0
    use_sampler: bool = False              # WeightedRandomSampler
    label_smoothing: float = 0.0
    drop_path_rate: float = 0.1
    amp: bool = True
    pretrained: bool = True                # False yalnızca hızlı test için
    num_workers: int = field(default_factory=lambda: 0 if os.name == "nt" else 2)  # Windows'ta 0 güvenli
    max_batch_size: Optional[int] = None   # ör. 16: daha büyük batch'ler gradient accumulation ile taklit edilir
    tta: bool = True                       # yatay çevirme TTA
    save_checkpoints: bool = True
    max_train_batches: Optional[int] = None  # hızlı test için

    # Deney adı (outputs/runs/<exp_name>/<model>/fold<k>/)
    exp_name: str = "main"

    def auto_vram(self, verbose: bool = True) -> "Config":
        """GPU belleğine göre max_batch_size ayarlar (6 GB RTX 3060 Laptop -> 16)."""
        try:
            import torch
            if torch.cuda.is_available():
                gb = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
                if gb < 7:
                    self.max_batch_size = 16
                elif gb < 11:
                    self.max_batch_size = 24
                if verbose:
                    print(f"GPU: {torch.cuda.get_device_name(0)} ({gb:.1f} GB) -> max_batch_size={self.max_batch_size}")
            elif verbose:
                print("[uyarı] CUDA GPU bulunamadı, CPU'da çok yavaş çalışır.")
        except Exception as e:
            print(f"[uyarı] GPU kontrol edilemedi: {e}")
        return self

    def model_cfg(self, model_key: str) -> dict:
        """Model havuzundaki ayarları Config ile birleştirir."""
        m = dict(MODEL_ZOO[model_key])
        m.setdefault("img_size", 224)
        m.setdefault("lr", self.lr)
        m.setdefault("batch_size", self.batch_size)
        m.setdefault("pretrained", True)
        return m

    @property
    def runs_dir(self) -> str:
        return os.path.join(self.output_dir, "runs", self.exp_name)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
