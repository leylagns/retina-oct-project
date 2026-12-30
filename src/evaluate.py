"""Değerlendirme ve model kıyaslama.

Üretilen çıktılar (outputs/metrics/<exp>/):
  model_comparison.csv          Macro-F1 ort±std, Balanced Acc, AUC, ECE, parametre, hız, sınıf bazlı recall/F1
  01_macro_f1_comparison.png    Modellerin Macro-F1 (ort ± std, 5 fold) karşılaştırması
  02_per_class_recall.png       Hangi model hangi hastalığı YAKALIYOR? (sınıf bazlı duyarlılık ısı haritası)
  03_per_class_f1.png           Sınıf bazlı F1 ısı haritası
  04_confusion_matrices.png     Normalize karmaşıklık matrisleri (tüm modeller)
  05_roc_<model>.png            Sınıf bazlı ROC eğrileri
  06_reliability.png            Kalibrasyon (reliability diagram + ECE)
  07_speed_vs_f1.png            Hız / boyut / başarı dengesi
  08_embeddings_<tsne|umap>.png Gömme uzayında sınıf kümeleri
  09_training_curves.png        Eğitim / doğrulama eğrileri
  mcnemar.csv                   En iyi model vs diğerleri istatistiksel test
  classification_report_<model>.txt
  report.md                     Tüm sonuçların özeti
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (auc, balanced_accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score, roc_curve)

from .config import CLASS_DISPLAY, CLASSES, NUM_CLASSES, Config

# Sabit sıralı kategorik palet (sınıf rengi her grafikte aynı)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CLASS_COLORS = {c: PALETTE[i] for i, c in enumerate(CLASSES)}
NAMES = [CLASS_DISPLAY[c] for c in CLASSES]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


# ---------------------------------------------------------------------------
# Sonuçları yükleme
# ---------------------------------------------------------------------------
def load_run(runs_dir: str, model_key: str, use_tta: bool = True) -> Optional[dict]:
    """Bir modelin tüm fold'larındaki test (out-of-fold) tahminlerini birleştirir."""
    fold_dirs = sorted(glob.glob(os.path.join(runs_dir, model_key, "fold*")))
    parts, summaries, feats = [], [], {}
    for d in fold_dirs:
        fp = os.path.join(d, "test_preds.npz")
        if not os.path.exists(fp):
            continue
        z = np.load(fp)
        k = int(os.path.basename(d).replace("fold", ""))
        probs = z["probs_tta"] if use_tta else z["probs"]
        parts.append(pd.DataFrame({"idx": z["idx"], "y": z["y"], "fold": k, "probs": list(probs)}))
        feats[k] = (z["idx"], z["y"], z["feats"])
        with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
            summaries.append(json.load(f))
    if not parts:
        return None
    oof = pd.concat(parts).sort_values("idx").reset_index(drop=True)
    return dict(model=model_key, oof=oof, P=np.stack(oof["probs"].values), y=oof["y"].values,
                summaries=pd.DataFrame(summaries), feats=feats)


def load_all(cfg: Config, model_keys: Optional[List[str]] = None) -> Dict[str, dict]:
    if model_keys is None:
        model_keys = sorted(os.path.basename(p) for p in glob.glob(os.path.join(cfg.runs_dir, "*"))
                            if os.path.isdir(p))
    runs = {}
    for mk in model_keys:
        r = load_run(cfg.runs_dir, mk, cfg.tta)
        if r is not None:
            runs[mk] = r
    return runs


def add_ensemble(runs: Dict[str, dict], members: List[str], name: str = "ensemble") -> Dict[str, dict]:
    """Seçilen modellerin olasılık ortalaması (aynı hasta bazlı fold'lar -> aynı test görüntüleri)."""
    base = runs[members[0]]
    P = np.mean([runs[m]["P"] for m in members], axis=0)
    oof = base["oof"].copy(); oof["probs"] = list(P)
    s = pd.DataFrame([dict(fold=k, params_m=sum(runs[m]["summaries"]["params_m"].iloc[0] for m in members),
                           ms_per_img=sum(runs[m]["summaries"].get("ms_per_img", pd.Series([np.nan])).dropna().mean()
                                          for m in members))
                      for k in sorted(oof["fold"].unique())])
    runs[name] = dict(model=name, oof=oof, P=P, y=base["y"], summaries=s, feats={}, members=members)
    return runs


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def safe_auc(y: np.ndarray, P: np.ndarray) -> float:
    """Makro OvR AUC; test fold'unda bulunmayan sınıfları atlar."""
    vals = [roc_auc_score(y == c, P[:, c]) for c in range(NUM_CLASSES) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(vals)) if vals else np.nan


def ece_score(y: np.ndarray, P: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = P.max(1), P.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def summarize(runs: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for mk, r in runs.items():
        oof, y, P = r["oof"], r["y"], r["P"]
        pred = P.argmax(1)
        per_fold = []
        for k, g in oof.groupby("fold"):
            Pk = np.stack(g["probs"].values); yk = g["y"].values
            per_fold.append(dict(f1=f1_score(yk, Pk.argmax(1), average="macro", labels=range(NUM_CLASSES), zero_division=0),
                                 bacc=balanced_accuracy_score(yk, Pk.argmax(1)), auc=safe_auc(yk, Pk)))
        pf = pd.DataFrame(per_fold)
        prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=range(NUM_CLASSES), zero_division=0)
        s = r["summaries"]
        row = dict(model=mk, n_folds=len(pf),
                   macro_f1_mean=pf["f1"].mean(), macro_f1_std=pf["f1"].std(ddof=0),
                   bal_acc_mean=pf["bacc"].mean(), bal_acc_std=pf["bacc"].std(ddof=0),
                   auc_mean=pf["auc"].mean(), auc_std=pf["auc"].std(ddof=0),
                   pooled_macro_f1=f1_score(y, pred, average="macro", zero_division=0),
                   accuracy=float((pred == y).mean()), ece=ece_score(y, P),
                   params_m=float(s["params_m"].iloc[0]) if "params_m" in s else np.nan,
                   ms_per_img=float(s["ms_per_img"].dropna().mean()) if "ms_per_img" in s and s["ms_per_img"].notna().any() else np.nan,
                   train_min=float(s["train_time_s"].sum() / 60) if "train_time_s" in s else np.nan)
        for i, c in enumerate(CLASSES):
            row[f"recall_{c}"] = rec[i]; row[f"precision_{c}"] = prec[i]; row[f"f1_{c}"] = f1[i]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)


def mcnemar_vs_best(runs: Dict[str, dict], summary: pd.DataFrame) -> pd.DataFrame:
    """En iyi modelin diğerlerinden anlamlı farklı olup olmadığı (kesin McNemar testi)."""
    from scipy.stats import binomtest
    best = summary["model"].iloc[0]
    yb = runs[best]["P"].argmax(1) == runs[best]["y"]
    rows = []
    for mk in summary["model"].iloc[1:]:
        yo = runs[mk]["P"].argmax(1) == runs[mk]["y"]
        b, c = int((yb & ~yo).sum()), int((~yb & yo).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
        rows.append(dict(best=best, other=mk, best_right_other_wrong=b, best_wrong_other_right=c, p_value=p,
                         significant_0_05=p < 0.05))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def plot_macro_f1(summary: pd.DataFrame, out: str) -> None:
    s = summary.sort_values("macro_f1_mean")
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.45 * len(s) + 1.8), sharey=True)
    for ax, (col, title) in zip(axes, [("macro_f1", "Macro-F1 (ana kriter)"), ("auc", "Makro ROC-AUC")]):
        ax.barh(s["model"], s[f"{col}_mean"], xerr=s[f"{col}_std"], color="#257de0", height=0.6,
                error_kw=dict(ecolor=INK2, capsize=3, lw=1))
        for i, (m, sd) in enumerate(zip(s[f"{col}_mean"], s[f"{col}_std"])):
            ax.text(m + (sd if np.isfinite(sd) else 0) + 0.01, i, f"{m:.3f}", va="center", color=INK, fontsize=9)
        ax.set_xlim(0, 1.08); ax.set_title(f"{title} — ort ± std ({int(s['n_folds'].max())} fold)", color=INK, loc="left")
        ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_per_class(summary: pd.DataFrame, metric: str, out: str, title: str) -> None:
    mat = summary.set_index("model")[[f"{metric}_{c}" for c in CLASSES]]
    mat.columns = NAMES
    fig, ax = plt.subplots(figsize=(1.05 * NUM_CLASSES + 2.5, 0.5 * len(mat) + 1.6))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, linewidths=2, linecolor="white",
                cbar_kws={"label": metric}, ax=ax)
    ax.set_title(title, color=INK, loc="left"); ax.set_ylabel(""); ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_confusion_grid(runs: Dict[str, dict], order: List[str], out_dir: str) -> None:
    n = len(order); cols = min(3, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.6 * rows), squeeze=False)
    for ax, mk in zip(axes.flat, order):
        y, pred = runs[mk]["y"], runs[mk]["P"].argmax(1)
        cm = confusion_matrix(y, pred, labels=range(NUM_CLASSES), normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, square=True,
                    xticklabels=NAMES, yticklabels=NAMES, linewidths=1, linecolor="white", ax=ax,
                    annot_kws={"fontsize": 8})
        ax.set_title(mk, color=INK, loc="left"); ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
        # tek model için ayrıca ham sayılarla kaydet
        f2, a2 = plt.subplots(figsize=(6, 5))
        cmr = confusion_matrix(y, pred, labels=range(NUM_CLASSES))
        sns.heatmap(cm, annot=np.array([[f"{cm[i,j]:.2f}\n({cmr[i,j]})" for j in range(NUM_CLASSES)]
                                         for i in range(NUM_CLASSES)]), fmt="", cmap="Blues", vmin=0, vmax=1,
                    xticklabels=NAMES, yticklabels=NAMES, square=True, ax=a2, annot_kws={"fontsize": 8})
        a2.set_title(f"{mk} — normalize karmaşıklık matrisi (oran / adet)", color=INK, loc="left")
        a2.set_xlabel("Tahmin"); a2.set_ylabel("Gerçek")
        f2.tight_layout(); f2.savefig(os.path.join(out_dir, f"cm_{mk}.png")); plt.close(f2)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Normalize karmaşıklık matrisleri (satır = gerçek sınıf, köşegen = recall)", color=INK)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "04_confusion_matrices.png")); plt.close(fig)


def plot_roc(r: dict, out: str) -> None:
    y, P = r["y"], r["P"]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for c, name in enumerate(CLASSES):
        if 0 < (y == c).sum() < len(y):
            fpr, tpr, _ = roc_curve(y == c, P[:, c])
            ax.plot(fpr, tpr, lw=2, color=CLASS_COLORS[name], label=f"{CLASS_DISPLAY[name]} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#bbbbbb", lw=1)
    ax.set_xlabel("Yanlış pozitif oranı"); ax.set_ylabel("Doğru pozitif oranı")
    ax.set_title(f"{r['model']} — sınıf bazlı ROC (one-vs-rest)", color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_reliability(runs: Dict[str, dict], order: List[str], out: str, n_bins: int = 10) -> None:
    n = len(order); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows), squeeze=False)
    bins = np.linspace(0, 1, n_bins + 1)
    for ax, mk in zip(axes.flat, order):
        y, P = runs[mk]["y"], runs[mk]["P"]
        conf, corr = P.max(1), P.argmax(1) == y
        accs, mids, cnt = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.any():
                accs.append(corr[m].mean()); mids.append((lo + hi) / 2); cnt.append(m.sum())
        ax.bar(mids, accs, width=1 / n_bins - 0.01, color="#257de0", label="Doğruluk")
        ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1, label="Mükemmel kalibrasyon")
        ax.set_title(f"{mk}  ECE={ece_score(y, P):.3f}", color=INK, loc="left", fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("Güven"); ax.set_ylabel("Doğruluk")
    axes.flat[0].legend(frameon=False, fontsize=8, loc="upper left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_speed_vs_f1(summary: pd.DataFrame, out: str) -> None:
    s = summary.dropna(subset=["ms_per_img"])
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(s["ms_per_img"], s["macro_f1_mean"], s=np.clip(s["params_m"], 3, 400) * 4, color="#257de0",
               alpha=0.75, edgecolor="white", linewidth=2)
    for _, r in s.iterrows():
        ax.annotate(f"{r['model']} ({r['params_m']:.0f}M)", (r["ms_per_img"], r["macro_f1_mean"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8, color=INK)
    ax.set_xlabel("Çıkarım süresi (ms / görüntü)"); ax.set_ylabel("Macro-F1 (ortalama)")
    ax.set_title("Hız – başarı dengesi (daire boyutu = parametre sayısı)", color=INK, loc="left")
    ax.grid(color="#eeeeee"); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def plot_embeddings(runs: Dict[str, dict], order: List[str], out: str, method: str = "tsne", fold: int = 0) -> None:
    """Her modelin (fold'a ait test görüntüleri için) gömme uzayı. İyi bir model sınıfları ayrı kümelere ayırır."""
    order = [m for m in order if fold in runs[m]["feats"]]
    if not order:
        return
    n = len(order); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    for ax, mk in zip(axes.flat, order):
        idx, y, X = runs[mk]["feats"][fold]
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
        if method == "umap":
            import umap
            Z = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X)
        else:
            from sklearn.manifold import TSNE
            Z = TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 4)), init="pca", random_state=0).fit_transform(X)
        for c, name in enumerate(CLASSES):
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=12, color=CLASS_COLORS[name], label=CLASS_DISPLAY[name],
                       edgecolor="white", linewidth=0.3)
        ax.set_title(mk, color=INK, loc="left"); ax.set_xticks([]); ax.set_yticks([])
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=NUM_CLASSES, frameon=False, markerscale=2)
    fig.suptitle(f"{method.upper()} — fold {fold} test görüntülerinin gömme uzayı", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(out); plt.close(fig)


def plot_training_curves(runs_dir: str, order: List[str], out: str) -> None:
    order = [m for m in order if glob.glob(os.path.join(runs_dir, m, "fold*", "history.csv"))]
    if not order:
        return
    n = len(order); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.2 * rows), squeeze=False)
    for ax, mk in zip(axes.flat, order):
        for fp in sorted(glob.glob(os.path.join(runs_dir, mk, "fold*", "history.csv"))):
            h = pd.read_csv(fp)
            ax.plot(h["epoch"], h["val_macro_f1"], color="#257de0", lw=1.5, alpha=0.8)
            ax.plot(h["epoch"], h["train_loss"] / max(1e-6, h["train_loss"].max()), color="#f47230", lw=1, alpha=0.6)
        ax.set_title(mk, color=INK, loc="left"); ax.set_ylim(0, 1.02); ax.set_xlabel("epoch")
    axes.flat[0].plot([], [], color="#257de0", label="val Macro-F1")
    axes.flat[0].plot([], [], color="#f47230", label="train loss (ölçekli)")
    axes.flat[0].legend(frameon=False, fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


# ---------------------------------------------------------------------------
# Kayıp fonksiyonu ablasyonu (WCE vs Focal vs Sampler)
# ---------------------------------------------------------------------------
def compare_experiments(output_dir: str, exps: List[str], model_key: str, out_dir: str) -> pd.DataFrame:
    rows = []
    for e in exps:
        r = load_run(os.path.join(output_dir, "runs", e), model_key)
        if r is None:
            continue
        s = summarize({e: r}).iloc[0].to_dict()
        rows.append(s)
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).rename(columns={"model": "experiment"})
    os.makedirs(out_dir, exist_ok=True)
    t.to_csv(os.path.join(out_dir, f"loss_ablation_{model_key}.csv"), index=False)
    plot_per_class(t.rename(columns={"experiment": "model"}), "recall",
                   os.path.join(out_dir, f"loss_ablation_{model_key}_recall.png"),
                   f"{model_key}: kayıp fonksiyonu / sampler karşılaştırması — sınıf bazlı recall")
    return t


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}" if np.isfinite(s) else f"{m:.3f}"


def run_evaluation(cfg: Config, model_keys: Optional[List[str]] = None, ensemble_top_k: int = 3,
                   embeddings: tuple = ("tsne", "umap")) -> pd.DataFrame:
    out_dir = os.path.join(cfg.output_dir, "metrics", cfg.exp_name)
    os.makedirs(out_dir, exist_ok=True)
    runs = load_all(cfg, model_keys)
    if not runs:
        raise RuntimeError(f"{cfg.runs_dir} altında sonuç bulunamadı.")
    summary = summarize(runs)
    members = []
    if ensemble_top_k and len(runs) >= 2:
        members = summary["model"].head(ensemble_top_k).tolist()
        runs = add_ensemble(runs, members, name=f"ensemble_top{len(members)}")
        summary = summarize(runs)
    order = summary["model"].tolist()
    summary.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)

    plot_macro_f1(summary, os.path.join(out_dir, "01_macro_f1_comparison.png"))
    plot_per_class(summary, "recall", os.path.join(out_dir, "02_per_class_recall.png"),
                   "Hangi model hangi hastalığı yakalıyor? — sınıf bazlı recall (duyarlılık)")
    plot_per_class(summary, "f1", os.path.join(out_dir, "03_per_class_f1.png"), "Sınıf bazlı F1")
    plot_confusion_grid(runs, order, out_dir)
    for mk in order:
        plot_roc(runs[mk], os.path.join(out_dir, f"05_roc_{mk}.png"))
        with open(os.path.join(out_dir, f"classification_report_{mk}.txt"), "w", encoding="utf-8") as f:
            f.write(classification_report(runs[mk]["y"], runs[mk]["P"].argmax(1), labels=range(NUM_CLASSES),
                                          target_names=NAMES, digits=3, zero_division=0))
    plot_reliability(runs, order, os.path.join(out_dir, "06_reliability.png"))
    plot_speed_vs_f1(summary, os.path.join(out_dir, "07_speed_vs_f1.png"))
    single = [m for m in order if not m.startswith("ensemble")]
    for meth in embeddings:
        try:
            plot_embeddings(runs, single, os.path.join(out_dir, f"08_embeddings_{meth}.png"), method=meth)
        except Exception as e:
            print(f"[uyarı] {meth} çizilemedi: {e}")
    plot_training_curves(cfg.runs_dir, single, os.path.join(out_dir, "09_training_curves.png"))
    mc = mcnemar_vs_best(runs, summary)
    mc.to_csv(os.path.join(out_dir, "mcnemar.csv"), index=False)

    # Markdown rapor
    lines = [f"# OCTDL model karşılaştırması — deney `{cfg.exp_name}`", "",
             f"Hasta bazlı {cfg.n_folds}-fold çapraz doğrulama; her görüntü tam olarak bir kez test edildi "
             f"(out-of-fold). TTA={'açık' if cfg.tta else 'kapalı'}, kayıp={cfg.loss}, sampler={cfg.use_sampler}.", "",
             "| Model | Macro-F1 | Balanced Acc | ROC-AUC | ECE | Param (M) | ms/görüntü |",
             "|---|---|---|---|---|---|---|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {fmt(r['macro_f1_mean'], r['macro_f1_std'])} | "
                     f"{fmt(r['bal_acc_mean'], r['bal_acc_std'])} | {fmt(r['auc_mean'], r['auc_std'])} | "
                     f"{r['ece']:.3f} | {r['params_m']:.1f} | {r['ms_per_img']:.1f} |")
    lines += ["", "## Sınıf bazlı recall (hastalığı yakalama oranı)", "",
              "| Model | " + " | ".join(NAMES) + " |", "|---" * (NUM_CLASSES + 1) + "|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | " + " | ".join(f"{r[f'recall_{c}']:.2f}" for c in CLASSES) + " |")
    if members:
        lines += ["", f"Ensemble üyeleri: {', '.join(members)}. Not: üyeler aynı OOF sonuçlarına göre seçildiği için "
                  "ensemble skoru hafif iyimser olabilir."]
    lines += ["", "## Grafikler", ""] + [f"![{os.path.basename(p)}]({os.path.basename(p)})"
                                         for p in sorted(glob.glob(os.path.join(out_dir, "0*.png")))]
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[ok] Değerlendirme çıktıları: {out_dir}")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--exp", default="main")
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    cfg_fp = os.path.join(a.output_dir, "runs", a.exp, "config.json")
    cfg = Config.load(cfg_fp) if os.path.exists(cfg_fp) else Config(output_dir=a.output_dir, exp_name=a.exp)
    cfg.output_dir = a.output_dir
    print(run_evaluation(cfg, a.models).round(3).to_string())
