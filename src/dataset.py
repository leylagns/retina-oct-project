"""OCTDL veri seti: metadata, hasta bazlı fold bölme, görüntü önbelleği,
PyTorch Dataset sınıfı ve Albumentations dönüşümleri."""
from __future__ import annotations

import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler

from .config import CLASSES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, Config

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


# ---------------------------------------------------------------------------
# 1) Metadata
# ---------------------------------------------------------------------------
def _find_labels_csv(data_root: str) -> Optional[str]:
    """labels.csv'yi önce data_root altında, sonra bir üst klasörde arar
    (Mendeley indirmesi OCTDL_labels.csv'yi data/ içine, görüntüleri data/OCTDL/ içine koyar)."""
    parent = os.path.dirname(os.path.abspath(data_root))
    for pattern in (os.path.join(data_root, "**", "*.csv"), os.path.join(parent, "*.csv")):
        cands = glob.glob(pattern, recursive=True)
        labeled = [c for c in cands if "label" in os.path.basename(c).lower()]
        if labeled:
            return sorted(labeled, key=len)[0]
    return None


def _index_images(data_root: str) -> Dict[str, str]:
    """data_root altındaki tüm görüntüleri dosya adı (uzantısız) -> yol olarak indeksler."""
    index = {}
    for p in glob.glob(os.path.join(data_root, "**", "*"), recursive=True):
        if p.lower().endswith(IMG_EXTS) and "__MACOSX" not in p:
            index[os.path.splitext(os.path.basename(p))[0]] = p
    return index


def _patient_from_name(stem: str) -> str:
    # OCTDL dosya adları örn. 'amd_1047099_1' -> hasta '1047099'
    m = re.match(r"^[A-Za-z]+_(\d+)_", stem)
    return m.group(1) if m else stem


def build_metadata(data_root: str, labels_csv: Optional[str] = None) -> pd.DataFrame:
    """Her görüntü için: path, label, label_idx, patient_id içeren DataFrame döndürür.

    labels.csv varsa (OCTDL resmi dosyası: file_name, disease, patient_id, ...) onu kullanır;
    yoksa klasör adından sınıfı, dosya adından hasta ID'sini çıkarır.
    """
    labels_csv = labels_csv or _find_labels_csv(data_root)
    index = _index_images(data_root)
    if not index:
        raise FileNotFoundError(f"'{data_root}' altında görüntü bulunamadı.")

    if labels_csv and os.path.exists(labels_csv):
        raw = pd.read_csv(labels_csv)
        raw.columns = [c.strip().lower() for c in raw.columns]
        fcol = "file_name" if "file_name" in raw.columns else raw.columns[0]
        lcol = "disease" if "disease" in raw.columns else "label"
        rows = []
        for _, r in raw.iterrows():
            stem = os.path.splitext(str(r[fcol]).strip())[0]
            if stem not in index:
                continue
            pid = str(r["patient_id"]) if "patient_id" in raw.columns else _patient_from_name(stem)
            rows.append(dict(file=stem, path=index[stem], label=str(r[lcol]).strip().upper(),
                             patient_id=pid,
                             eye=r.get("eye", None), sex=r.get("sex", None)))
        df = pd.DataFrame(rows)
        missing = len(raw) - len(df)
        if missing:
            print(f"[uyarı] labels.csv'deki {missing} satırın görüntüsü bulunamadı.")
    else:
        print("[bilgi] labels.csv bulunamadı; sınıf klasör adından, hasta ID dosya adından alınıyor.")
        rows = []
        for stem, p in index.items():
            lab = os.path.basename(os.path.dirname(p)).upper()
            if lab == "NORMAL":
                lab = "NO"
            rows.append(dict(file=stem, path=p, label=lab, patient_id=_patient_from_name(stem)))
        df = pd.DataFrame(rows)

    df = df[df["label"].isin(CLASSES)].copy()
    # Aynı hasta farklı sınıflarda olabilir; grup anahtarını hasta ID'si olarak tutuyoruz.
    df["label_idx"] = df["label"].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    df = df.sort_values("file").reset_index(drop=True)
    df["idx"] = np.arange(len(df))
    return df


# ---------------------------------------------------------------------------
# 2) Hasta bazlı bölme (veri sızıntısı yok)
# ---------------------------------------------------------------------------
def make_splits(df: pd.DataFrame, n_folds: int = 5, inner_val_splits: int = 6,
                seed: int = 42) -> pd.DataFrame:
    """Her fold k için 'split_k' sütunu ekler: 'train' | 'val' | 'test'.

    Dış döngü: StratifiedGroupKFold(n_folds) -> test (~%20)
    İç döngü : kalan veride StratifiedGroupKFold(inner_val_splits) -> val (~%13-15)
    Aynı hastanın tüm görüntüleri her zaman aynı bölmededir.
    """
    df = df.copy()
    y, g = df["label_idx"].values, df["patient_id"].values
    outer = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df["fold"] = -1
    for k, (_, te) in enumerate(outer.split(df, y, g)):
        df.loc[te, "fold"] = k
    for k in range(n_folds):
        split = np.array(["train"] * len(df), dtype=object)
        split[df["fold"].values == k] = "test"
        rest = np.where(df["fold"].values != k)[0]
        inner = StratifiedGroupKFold(n_splits=inner_val_splits, shuffle=True, random_state=seed + k)
        _, va = next(inner.split(rest, y[rest], g[rest]))
        split[rest[va]] = "val"
        df[f"split_{k}"] = split
    return df


def check_no_leakage(df: pd.DataFrame, n_folds: int) -> None:
    for k in range(n_folds):
        s = df[f"split_{k}"]
        sets = {n: set(df.loc[s == n, "patient_id"]) for n in ("train", "val", "test")}
        assert not (sets["train"] & sets["test"]), f"fold {k}: train/test hasta çakışması!"
        assert not (sets["train"] & sets["val"]), f"fold {k}: train/val hasta çakışması!"
        assert not (sets["val"] & sets["test"]), f"fold {k}: val/test hasta çakışması!"
    print(f"[ok] {n_folds} fold'un hiçbirinde hasta sızıntısı yok.")


def split_summary(df: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    rows = []
    for k in range(n_folds):
        for part in ("train", "val", "test"):
            sub = df[df[f"split_{k}"] == part]
            r = {"fold": k, "split": part, "n_img": len(sub), "n_patient": sub["patient_id"].nunique()}
            r.update(sub["label"].value_counts().reindex(CLASSES, fill_value=0).to_dict())
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3) Görüntü ön işleme ve RAM önbelleği
# ---------------------------------------------------------------------------
def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if h == w:
        return img
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    return cv2.copyMakeBorder(img, top, s - h - top, left, s - w - left, cv2.BORDER_CONSTANT, value=0)


def load_gray(path: str, img_size: int, clahe: bool = True, clahe_clip: float = 2.0,
              pad: bool = False) -> np.ndarray:
    """Görüntüyü gri tonlamalı okur, (opsiyonel) CLAHE uygular, kare boyuta getirir."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Okunamadı: {path}")
    if pad:
        img = pad_to_square(img)
    if clahe:
        img = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(img)
    return cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)


def load_image_cache(df: pd.DataFrame, cfg: Config, img_size: int) -> np.ndarray:
    """Tüm görüntüleri (N, S, S) uint8 dizisine yükler ve diske önbellekler.
    OCTDL ~2000 görüntü -> 224'te ~100MB, 384'te ~300MB. Her epoch JPEG çözmekten kurtarır."""
    tag = f"{img_size}_clahe{int(cfg.clahe)}_{cfg.clahe_clip}_pad{int(cfg.pad_to_square)}_n{len(df)}"
    cache_dir = os.path.join(cfg.output_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    fp = os.path.join(cache_dir, f"images_{tag}.npy")
    if os.path.exists(fp):
        arr = np.load(fp)
        if arr.shape[0] == len(df):
            return arr
    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(lambda p: load_gray(p, img_size, cfg.clahe, cfg.clahe_clip, cfg.pad_to_square),
                           df["path"].tolist()))
    arr = np.stack(imgs).astype(np.uint8)
    np.save(fp, arr)
    return arr


# ---------------------------------------------------------------------------
# 4) Dönüşümler (anatomiyi bozmayan augmentasyon; dikey çevirme YOK)
# ---------------------------------------------------------------------------
def get_transforms(train: bool, speckle: bool = True) -> A.Compose:
    norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]
    if not train:
        return A.Compose(norm)
    aug = [
        A.HorizontalFlip(p=0.5),
        A.Affine(rotate=(-10, 10), scale=(0.95, 1.05), translate_percent=(-0.03, 0.03), p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    ]
    if speckle:
        # OCT'ye özgü çarpımsal (speckle) gürültü
        aug.append(A.MultiplicativeNoise(multiplier=(0.85, 1.15), elementwise=True, p=0.3))
    return A.Compose(aug + norm)


def gray_to_rgb(img: np.ndarray) -> np.ndarray:
    return np.repeat(img[..., None], 3, axis=2)


class OCTDataset(Dataset):
    """Önbellekteki gri görüntüleri 3 kanala çevirip dönüşüm uygular.
    __getitem__ -> (tensor[3,H,W], label, global_idx)"""

    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: np.ndarray, transform: A.Compose):
        self.images, self.labels, self.indices, self.transform = images, labels, np.asarray(indices), transform

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, int]:
        j = int(self.indices[i])
        x = self.transform(image=gray_to_rgb(self.images[j]))["image"]
        return x, int(self.labels[j]), j


# ---------------------------------------------------------------------------
# 5) Sınıf dengesizliği yardımcıları
# ---------------------------------------------------------------------------
def compute_class_weights(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Frekansla ters orantılı ağırlıklar: w_c = N / (C * n_c) (ortalaması ~1)."""
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts[counts == 0] = 1.0
    w = len(labels) / (num_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def make_weighted_sampler(labels: np.ndarray, num_classes: int = NUM_CLASSES) -> WeightedRandomSampler:
    w = compute_class_weights(labels, num_classes).numpy()[labels]
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(labels), replacement=True)
