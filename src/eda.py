"""Veri seti keşfi (EDA): Colab'da veri setinin içeriğini göstermek için."""
from __future__ import annotations

import os
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CLASS_DISPLAY, CLASSES
from .dataset import IMG_EXTS, get_transforms, gray_to_rgb, load_gray, split_summary
from .evaluate import CLASS_COLORS, INK, INK2

NAMES = [CLASS_DISPLAY[c] for c in CLASSES]
SAVE_DIR: Optional[str] = None   # ayarlanırsa grafikler PNG olarak da kaydedilir (run_all.py --eda)


def _finish(fig, name: str) -> None:
    if SAVE_DIR:
        os.makedirs(SAVE_DIR, exist_ok=True)
        fig.savefig(os.path.join(SAVE_DIR, f"{name}.png"), dpi=120)
    plt.show()


def show_tree(root: str, max_files: int = 3) -> None:
    """Klasör yapısını, her klasördeki dosya sayısıyla yazdırır."""
    print(root)
    for item in sorted(os.listdir(root)):
        p = os.path.join(root, item)
        if os.path.isdir(p):
            files = sorted(f for f in os.listdir(p) if f.lower().endswith(IMG_EXTS))
            print(f"├── {item}/  ({len(files)} görüntü)")
            for f in files[:max_files]:
                print(f"│   ├── {f}")
            if len(files) > max_files:
                print("│   └── ...")
        else:
            print(f"├── {item}  ({os.path.getsize(p) / 1e3:.0f} KB)")


def class_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("label")
    t = pd.DataFrame({"görüntü": g.size(), "hasta": g["patient_id"].nunique()}).reindex(CLASSES)
    t["görüntü / hasta"] = (t["görüntü"] / t["hasta"]).round(2)
    t["oran %"] = (100 * t["görüntü"] / t["görüntü"].sum()).round(1)
    t.index = [f"{CLASS_DISPLAY[c]} ({c})" for c in t.index]
    t.loc["TOPLAM"] = [len(df), df["patient_id"].nunique(), round(len(df) / df["patient_id"].nunique(), 2), 100.0]
    return t


def plot_class_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    img = df["label"].value_counts().reindex(CLASSES)
    pat = df.groupby("label")["patient_id"].nunique().reindex(CLASSES)
    for ax, s, t in [(axes[0], img, "Sınıf başına görüntü"), (axes[1], pat, "Sınıf başına hasta")]:
        ax.barh(NAMES[::-1], s.values[::-1], color=[CLASS_COLORS[c] for c in CLASSES][::-1], height=0.6)
        for i, v in enumerate(s.values[::-1]):
            ax.text(v, i, f" {v}", va="center", color=INK, fontsize=9)
        ax.set_title(t, loc="left", color=INK); ax.set_xlim(0, s.max() * 1.15)
    ipp = df.groupby("patient_id").size()
    axes[2].hist(ipp, bins=np.arange(1, ipp.max() + 2) - 0.5, color="#257de0", rwidth=0.85)
    axes[2].set_title(f"Hasta başına görüntü sayısı (ort {ipp.mean():.1f}, maks {ipp.max()})", loc="left", color=INK)
    axes[2].set_xlabel("görüntü sayısı"); axes[2].set_ylabel("hasta sayısı")
    fig.suptitle("Sınıf dengesizliği belirgin: bu yüzden ağırlıklı kayıp, sampler ve Macro-F1 kullanıyoruz",
                 color=INK2, fontsize=10)
    fig.tight_layout(); _finish(fig, "01_class_distribution")


def plot_metadata(df: pd.DataFrame) -> None:
    cols = [c for c in ("sex", "eye") if c in df.columns and df[c].notna().any()]
    if not cols:
        print("labels.csv'de cinsiyet/göz bilgisi yok."); return
    fig, axes = plt.subplots(1, len(cols), figsize=(7 * len(cols), 3.8), squeeze=False)
    for ax, c in zip(axes[0], cols):
        ct = pd.crosstab(df["label"], df[c]).reindex(CLASSES)
        ct.index = NAMES
        ct.plot.bar(ax=ax, color=["#257de0", "#f47230", "#00b894"][:ct.shape[1]], width=0.75, rot=0)
        ax.set_title(f"Sınıflara göre {c}", loc="left", color=INK); ax.legend(frameon=False)
    fig.tight_layout(); _finish(fig, "02_metadata")


def sample_grid(df: pd.DataFrame, n_per_class: int = 5, seed: int = 0) -> None:
    """Her sınıftan örnek görüntüler (orijinal en-boy oranıyla)."""
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASSES), n_per_class, figsize=(3.2 * n_per_class, 2.2 * len(CLASSES)))
    for r, c in enumerate(CLASSES):
        sub = df[df["label"] == c]
        pick = rng.choice(len(sub), min(n_per_class, len(sub)), replace=False)
        for k in range(n_per_class):
            ax = axes[r, k]; ax.axis("off")
            if k < len(pick):
                row = sub.iloc[pick[k]]
                ax.imshow(cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE), cmap="gray", aspect="auto")
                ax.set_title(f"hasta {row['patient_id']}", fontsize=8, color=INK2)
        axes[r, 0].text(-0.05, 0.5, NAMES[r], transform=axes[r, 0].transAxes, ha="right", va="center",
                        rotation=90, fontsize=12, fontweight="bold", color=CLASS_COLORS[c])
    fig.suptitle("Her sınıftan rastgele OCT B-scan örnekleri", color=INK)
    fig.tight_layout(); _finish(fig, "03_samples")


def image_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Boyut ve yoğunluk istatistikleri (tüm görüntüler)."""
    rows = []
    for _, r in df.iterrows():
        g = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        rows.append(dict(label=r["label"], h=g.shape[0], w=g.shape[1], mean=g.mean(), std=g.std(),
                         sharpness=cv2.Laplacian(g, cv2.CV_64F).var()))
    st = pd.DataFrame(rows)
    sizes = (st["w"].astype(str) + "×" + st["h"].astype(str)).value_counts()
    print("En sık görüntü boyutları (genişlik×yükseklik):"); print(sizes.head(8).to_string())
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.8))
    for ax, col, t in [(axes[0], "mean", "Ortalama parlaklık"), (axes[1], "std", "Kontrast (std)"),
                       (axes[2], "sharpness", "Keskinlik (Laplacian varyansı)")]:
        data = [st.loc[st["label"] == c, col] for c in CLASSES]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True)
        ax.set_xticks(range(1, len(NAMES) + 1)); ax.set_xticklabels(NAMES)
        for patch, c in zip(bp["boxes"], CLASSES):
            patch.set_facecolor(CLASS_COLORS[c]); patch.set_alpha(0.6)
        ax.set_title(t, loc="left", color=INK)
    fig.tight_layout(); _finish(fig, "04_image_stats")
    return st


def preprocessing_demo(df: pd.DataFrame, img_size: int = 224, n_aug: int = 4, seed: int = 1) -> None:
    """Orijinal -> CLAHE -> model girişi -> augmentasyon örnekleri."""
    rng = np.random.default_rng(seed)
    row = df.iloc[int(rng.integers(len(df)))]
    raw = cv2.imread(row["path"], cv2.IMREAD_GRAYSCALE)
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(raw)
    inp = load_gray(row["path"], img_size, clahe=True)
    tf = get_transforms(True, speckle=True)
    fig, axes = plt.subplots(1, 3 + n_aug, figsize=(3 * (3 + n_aug), 3.2))
    axes[0].imshow(raw, cmap="gray", aspect="auto"); axes[0].set_title("Orijinal")
    axes[1].imshow(clahe, cmap="gray", aspect="auto"); axes[1].set_title("CLAHE")
    axes[2].imshow(inp, cmap="gray"); axes[2].set_title(f"Model girişi {img_size}²")
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    for k in range(n_aug):
        x = tf(image=gray_to_rgb(inp))["image"].numpy().transpose(1, 2, 0)
        axes[3 + k].imshow(np.clip(x * std + mean, 0, 1)); axes[3 + k].set_title(f"Augmentasyon {k + 1}")
    for a in axes:
        a.axis("off")
    fig.suptitle(f"Ön işleme hattı — {CLASS_DISPLAY[row['label']]} ({row['file']})", color=INK)
    fig.tight_layout(); _finish(fig, "05_preprocessing")


def plot_folds(df: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Her fold'un train/val/test bölmelerindeki sınıf dağılımı."""
    s = split_summary(df, n_folds)
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.6), sharey=True)
    for ax, part in zip(axes, ("train", "val", "test")):
        m = s[s["split"] == part].set_index("fold")[CLASSES]
        import seaborn as sns
        sns.heatmap(m.rename(columns=CLASS_DISPLAY), annot=True, fmt="d", cmap="Blues", cbar=False,
                    linewidths=2, linecolor="white", ax=ax)
        n = s[s["split"] == part]
        ax.set_title(f"{part}: ~{n['n_img'].mean():.0f} görüntü / ~{n['n_patient'].mean():.0f} hasta", loc="left", color=INK)
    fig.suptitle("Hasta bazlı 5-fold bölme — her fold'da sınıf sayıları (aynı hasta asla iki bölmede değil)", color=INK)
    fig.tight_layout(); _finish(fig, "06_folds")
    return s
