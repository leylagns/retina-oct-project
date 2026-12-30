"""Açıklanabilirlik (XAI) ve hata analizi.

Model NEREYE bakarak karar veriyor ve hastalığı yakalayabiliyor mu?

Çıktılar (outputs/gradcam_results/<exp>/):
  <model>/class_gallery.png        Her sınıf: orijinal | ısı haritası | overlay (doğru) | yanlış tahmin örneği
  <model>/normal_vs_disease.png    Normal doku ile her hastalıkta odak bölgesi yan yana
  <model>/cam_methods.png          Grad-CAM vs Grad-CAM++ vs Score-CAM vs Integrated Gradients
  <model>/errors/*.png             Her yanlış tahmin: görüntü, ısı haritası, ilk-3 olasılık
  <model>/errors.csv               Yanlışlar + güven + görüntü kalitesi + odak skoru + hata tipi
  <model>/error_analysis.png       Güven dağılımı, kalite metrikleri, en sık karışan sınıf çiftleri
  cross_model_<easy|hard>.png      Aynı görüntüde TÜM modellerin tahmini ve baktığı yer
  focus_scores.csv / focus_scores.png   Isı haritası enerjisinin retina içinde kalan oranı (model x sınıf)
  hard_cases_all_models.png        Tüm modellerin yanıldığı görüntüler (etiket gürültüsü / zor vakalar)
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, ScoreCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .config import CLASS_DISPLAY, CLASSES, IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, Config
from .dataset import load_image_cache
from .evaluate import CLASS_COLORS, INK, INK2, load_run
from .model import get_cam_target, load_checkpoint

NAMES = [CLASS_DISPLAY[c] for c in CLASSES]
CAM_METHODS = {"Grad-CAM": GradCAM, "Grad-CAM++": GradCAMPlusPlus, "Score-CAM": ScoreCAM}


# ---------------------------------------------------------------------------
# Görüntü yardımcıları
# ---------------------------------------------------------------------------
def to_tensor(gray: np.ndarray) -> torch.Tensor:
    x = np.repeat(gray[..., None], 3, 2).astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


def retina_mask(gray: np.ndarray) -> np.ndarray:
    """Retina dokusunun kaba maskesi (Otsu + morfoloji + en büyük bileşen)."""
    g = cv2.GaussianBlur(gray, (7, 7), 0)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = max(3, gray.shape[0] // 20)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k * 2, k)))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(th)
    if n <= 1:
        return np.ones_like(gray, bool)
    big = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = (lab == big).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m.astype(bool)


def focus_score(cam: np.ndarray, mask: np.ndarray) -> float:
    """Isı haritası enerjisinin yüzde kaçı retina dokusu üzerinde (1 = tamamen doku içinde)."""
    return float((cam * mask).sum() / (cam.sum() + 1e-8))


def image_quality(gray: np.ndarray) -> Dict[str, float]:
    """Basit görüntü kalitesi göstergeleri."""
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    noise = float(np.std(gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)))
    return dict(sharpness=float(sharp), noise=noise, mean_intensity=float(gray.mean()),
                contrast=float(gray.std()))


def overlay(gray: np.ndarray, cam: np.ndarray, w: float = 0.55) -> np.ndarray:
    rgb = np.repeat(gray[..., None], 3, 2).astype(np.float32) / 255.0
    return show_cam_on_image(rgb, cam, use_rgb=True, image_weight=w)


# ---------------------------------------------------------------------------
# CAM motoru
# ---------------------------------------------------------------------------
class CamEngine:
    def __init__(self, model, model_key: str, device: str):
        self.model, self.key, self.device = model, model_key, device
        self.layers, self.reshape = get_cam_target(model, model_key)
        self._cams = {}

    def _cam(self, method: str):
        if method not in self._cams:
            c = CAM_METHODS[method](model=self.model, target_layers=self.layers, reshape_transform=self.reshape)
            if method == "Score-CAM":
                c.batch_size = 32
            self._cams[method] = c
        return self._cams[method]

    def __call__(self, grays: List[np.ndarray], targets: List[int], method: str = "Grad-CAM") -> np.ndarray:
        x = torch.stack([to_tensor(g) for g in grays]).to(self.device)
        if method == "Integrated Gradients":
            return np.stack([self.integrated_gradients(x[i:i + 1], t) for i, t in enumerate(targets)])
        cams = self._cam(method)(input_tensor=x, targets=[ClassifierOutputTarget(int(t)) for t in targets])
        return np.nan_to_num(cams)

    def integrated_gradients(self, x: torch.Tensor, target: int, steps: int = 32) -> np.ndarray:
        base = ((torch.zeros(3) - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)).view(1, 3, 1, 1).to(x)
        alphas = torch.linspace(0, 1, steps, device=x.device).view(-1, 1, 1, 1)
        grads = []
        for chunk in torch.split(alphas, 8):
            xi = (base + chunk * (x - base)).requires_grad_(True)
            out = self.model(xi)[:, target].sum()
            grads.append(torch.autograd.grad(out, xi)[0].detach())
        attr = ((x - base) * torch.cat(grads).mean(0, keepdim=True)).abs().sum(1)[0].cpu().numpy()
        attr = cv2.GaussianBlur(attr, (0, 0), sigmaX=max(1.0, attr.shape[0] / 60))
        return np.clip(attr / (np.percentile(attr, 99.5) + 1e-8), 0, 1)

    def predict(self, grays: List[np.ndarray]) -> np.ndarray:
        x = torch.stack([to_tensor(g) for g in grays]).to(self.device)
        with torch.no_grad():
            return torch.softmax(self.model(x), 1).cpu().numpy()


class FoldModels:
    """Her görüntü için, o görüntüyü test olarak görmüş fold modelini kullanır (sızıntısız XAI)."""

    def __init__(self, cfg: Config, model_key: str, device: str):
        self.cfg, self.key, self.device = cfg, model_key, device
        self.fold, self.engine = None, None

    def get(self, fold: int) -> CamEngine:
        if self.fold != fold:
            self.engine = None
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            fp = os.path.join(self.cfg.runs_dir, self.key, f"fold{fold}", "best_model.pth")
            if not os.path.exists(fp):
                raise FileNotFoundError(f"Checkpoint yok: {fp} (save_checkpoints=True ile eğitin)")
            self.engine = CamEngine(load_checkpoint(self.key, self.cfg, fp, self.device), self.key, self.device)
            self.fold = fold
        return self.engine


# ---------------------------------------------------------------------------
# Analiz sınıfı
# ---------------------------------------------------------------------------
class XAIAnalyzer:
    def __init__(self, cfg: Config, df: pd.DataFrame, model_keys: List[str], device: Optional[str] = None,
                 seed: int = 0):
        self.cfg, self.df = cfg, df
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.out = os.path.join(cfg.output_dir, "gradcam_results", cfg.exp_name)
        os.makedirs(self.out, exist_ok=True)
        self.runs = {}
        for mk in model_keys:
            r = load_run(cfg.runs_dir, mk, cfg.tta)
            if r is not None:
                o = r["oof"].copy()
                P = np.stack(o["probs"].values)
                o["pred"] = P.argmax(1); o["conf"] = P.max(1)
                o["p_true"] = P[np.arange(len(o)), o["y"].values]
                o["P"] = list(P)
                self.runs[mk] = o.set_index("idx")
        self.models = list(self.runs)
        self._img = {}
        self.rng = np.random.default_rng(seed)

    # --- yardımcılar
    def images(self, mk: str) -> np.ndarray:
        s = self.cfg.model_cfg(mk)["img_size"]
        if s not in self._img:
            self._img[s] = load_image_cache(self.df, self.cfg, s)
        return self._img[s]

    def cams_for(self, mk: str, idxs: List[int], targets: List[int], method="Grad-CAM",
                 fm: Optional[FoldModels] = None) -> Dict[int, np.ndarray]:
        """idx -> cam; görüntüler fold'larına göre gruplanır, her fold modeli bir kez yüklenir."""
        fm = fm or FoldModels(self.cfg, mk, self.device)
        imgs, o, res = self.images(mk), self.runs[mk], {}
        order = sorted(range(len(idxs)), key=lambda i: o.loc[idxs[i], "fold"])
        bs = 4 if method == "Score-CAM" else 16
        for start in range(0, len(order), bs):
            chunk = order[start:start + bs]
            folds = {int(o.loc[idxs[i], "fold"]) for i in chunk}
            for f in sorted(folds):
                sub = [i for i in chunk if int(o.loc[idxs[i], "fold"]) == f]
                eng = fm.get(f)
                cams = eng([imgs[idxs[i]] for i in sub], [targets[i] for i in sub], method)
                for i, c in zip(sub, cams):
                    res[idxs[i]] = c
        return res

    def pick(self, mk: str, cls: int, correct: bool, mode: str = "confident") -> Optional[int]:
        o = self.runs[mk]
        sub = o[(o["y"] == cls) & ((o["pred"] == cls) == correct)]
        if sub.empty:
            return None
        if mode == "confident":
            return int(sub["conf"].idxmax())
        if mode == "random":
            return int(self.rng.choice(sub.index.values))
        return int(sub["p_true"].idxmin())

    def pick_any(self, mk: str, cls: int) -> Optional[int]:
        i = self.pick(mk, cls, True)
        return i if i is not None else self.pick(mk, cls, False)

    def _title(self, mk: str, idx: int) -> str:
        r = self.runs[mk].loc[idx]
        ok = "✓" if r["pred"] == r["y"] else "✗"
        return f"{ok} {NAMES[int(r['pred'])]} ({r['conf']:.2f})"

    # --- 1) Sınıf galerisi
    def class_gallery(self, mk: str) -> str:
        imgs, o = self.images(mk), self.runs[mk]
        ok = {c: self.pick(mk, c, True) for c in range(NUM_CLASSES)}
        bad = {c: self.pick(mk, c, False, "confident") for c in range(NUM_CLASSES)}
        want = [(i, int(o.loc[i, "pred"])) for i in list(ok.values()) + list(bad.values()) if i is not None]
        cams = self.cams_for(mk, [w[0] for w in want], [w[1] for w in want])
        fig, axes = plt.subplots(NUM_CLASSES, 5, figsize=(15, 2.9 * NUM_CLASSES))
        heads = ["Orijinal (doğru)", "Isı haritası", "Overlay — doğru tahmin", "Orijinal (kaçırılan)", "Overlay — yanlış tahmin"]
        for c in range(NUM_CLASSES):
            row = axes[c]
            for a in row:
                a.axis("off")
            i = ok[c]
            if i is not None:
                row[0].imshow(imgs[i], cmap="gray"); row[1].imshow(cams[i], cmap="jet", vmin=0, vmax=1)
                row[2].imshow(overlay(imgs[i], cams[i]))
                row[2].set_title(f"{self._title(mk, i)}  odak={focus_score(cams[i], retina_mask(imgs[i])):.2f}", fontsize=9)
            else:
                row[0].text(0.5, 0.5, "doğru örnek yok", ha="center", color=INK2)
            j = bad[c]
            if j is not None:
                row[3].imshow(imgs[j], cmap="gray"); row[4].imshow(overlay(imgs[j], cams[j]))
                row[4].set_title(f"{self._title(mk, j)}", fontsize=9, color="#dc3c3d")
            else:
                row[3].text(0.5, 0.5, "kaçırılan örnek yok", ha="center", color=INK2)
            row[0].text(-0.08, 0.5, NAMES[c], transform=row[0].transAxes, rotation=90, va="center", ha="right",
                        fontsize=13, color=CLASS_COLORS[CLASSES[c]], fontweight="bold")
        for a, h in zip(axes[0], heads):
            a.set_title(h if not a.get_title() else f"{h}\n{a.get_title()}", fontsize=10)
        recall = [(o[o["y"] == c]["pred"] == c).mean() for c in range(NUM_CLASSES)]
        fig.suptitle(f"{mk} — her sınıf için Grad-CAM. Recall: " +
                     ", ".join(f"{n} {r:.2f}" for n, r in zip(NAMES, recall)), color=INK, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(self.out, mk, "class_gallery.png"); os.makedirs(os.path.dirname(fp), exist_ok=True)
        fig.savefig(fp, dpi=120); plt.close(fig)
        return fp

    # --- 2) Normal vs hastalık
    def normal_vs_disease(self, mk: str) -> str:
        imgs, o = self.images(mk), self.runs[mk]
        order = [CLASSES.index("NO")] + [c for c in range(NUM_CLASSES) if CLASSES[c] != "NO"]
        sel = [(c, self.pick_any(mk, c)) for c in order]
        sel = [(c, i) for c, i in sel if i is not None]
        cams = self.cams_for(mk, [i for _, i in sel], [int(o.loc[i, "pred"]) for _, i in sel])
        fig, axes = plt.subplots(2, len(sel), figsize=(2.6 * len(sel), 5.6), squeeze=False)
        for k, (c, i) in enumerate(sel):
            axes[0, k].imshow(imgs[i], cmap="gray")
            axes[0, k].set_title(NAMES[c], color=CLASS_COLORS[CLASSES[c]], fontweight="bold")
            axes[1, k].imshow(overlay(imgs[i], cams[i]))
            axes[1, k].set_title(f"{self._title(mk, i)}\nodak={focus_score(cams[i], retina_mask(imgs[i])):.2f}", fontsize=8)
            axes[0, k].axis("off"); axes[1, k].axis("off")
        fig.suptitle(f"{mk} — sağlıklı dokuda vs hastalıklı dokuda modelin odağı (Grad-CAM)", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(self.out, mk, "normal_vs_disease.png"); os.makedirs(os.path.dirname(fp), exist_ok=True)
        fig.savefig(fp, dpi=120); plt.close(fig)
        return fp

    # --- 3) Yöntem karşılaştırması
    def method_comparison(self, mk: str, methods=("Grad-CAM", "Grad-CAM++", "Score-CAM", "Integrated Gradients")) -> str:
        imgs, o = self.images(mk), self.runs[mk]
        sel = [(c, self.pick_any(mk, c)) for c in range(NUM_CLASSES)]
        sel = [(c, i) for c, i in sel if i is not None]
        idxs, tg = [i for _, i in sel], [int(o.loc[i, "pred"]) for _, i in sel]
        fm = FoldModels(self.cfg, mk, self.device)
        all_cams = {}
        for m in methods:
            try:
                all_cams[m] = self.cams_for(mk, idxs, tg, m, fm)
            except Exception as e:
                print(f"[uyarı] {mk} {m}: {e}")
        cols = ["Orijinal"] + list(all_cams)
        fig, axes = plt.subplots(len(sel), len(cols), figsize=(2.8 * len(cols), 2.6 * len(sel)), squeeze=False)
        for r, (c, i) in enumerate(sel):
            axes[r, 0].imshow(imgs[i], cmap="gray")
            axes[r, 0].set_ylabel(NAMES[c])
            axes[r, 0].set_title(f"{NAMES[c]} → {self._title(mk, i)}", fontsize=8)
            for k, m in enumerate(all_cams, start=1):
                axes[r, k].imshow(overlay(imgs[i], all_cams[m][i]))
                if r == 0:
                    axes[r, k].set_title(m)
            for a in axes[r]:
                a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"{mk} — açıklama yöntemleri karşılaştırması", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(self.out, mk, "cam_methods.png"); os.makedirs(os.path.dirname(fp), exist_ok=True)
        fig.savefig(fp, dpi=120); plt.close(fig)
        return fp

    # --- 4) Modeller arası karşılaştırma
    def cross_model(self, mode: str = "easy", models: Optional[List[str]] = None) -> str:
        """mode='easy': her sınıftan rastgele bir görüntü; 'hard': modellerin ortalama en çok zorlandığı görüntü."""
        models = models or self.models
        common = set.intersection(*[set(self.runs[m].index) for m in models])
        ref = self.runs[models[0]]
        sel = []
        for c in range(NUM_CLASSES):
            cand = [i for i in common if ref.loc[i, "y"] == c]
            if not cand:
                continue
            if mode == "hard":
                pt = np.mean([[self.runs[m].loc[i, "p_true"] for i in cand] for m in models], axis=0)
                sel.append((c, int(cand[int(np.argmin(pt))])))
            else:
                sel.append((c, int(self.rng.choice(cand))))
        cams = {m: self.cams_for(m, [i for _, i in sel], [int(self.runs[m].loc[i, "pred"]) for _, i in sel])
                for m in models}
        fig, axes = plt.subplots(len(sel), len(models) + 1, figsize=(2.4 * (len(models) + 1), 2.5 * len(sel)), squeeze=False)
        for r, (c, i) in enumerate(sel):
            g = self.images(models[0])[i]
            axes[r, 0].imshow(g, cmap="gray"); axes[r, 0].set_title(f"Gerçek: {NAMES[c]}", fontsize=9,
                                                                    color=CLASS_COLORS[CLASSES[c]], fontweight="bold")
            for k, m in enumerate(models, start=1):
                ok = self.runs[m].loc[i, "pred"] == c
                axes[r, k].imshow(overlay(self.images(m)[i], cams[m][i]))
                axes[r, k].set_title(self._title(m, i), fontsize=8, color=INK if ok else "#dc3c3d")
                if r == 0:
                    axes[r, k].set_title(f"{m}\n{self._title(m, i)}", fontsize=8, color=INK if ok else "#dc3c3d")
            for a in axes[r]:
                a.axis("off")
        lab = "rastgele örnekler" if mode == "easy" else "en zor örnekler (modellerin ort. en düşük doğru-sınıf olasılığı)"
        fig.suptitle(f"Aynı görüntüde tüm modeller — {lab}. ✓ doğru, ✗ yanlış; parantez = güven", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(self.out, f"cross_model_{mode}.png")
        fig.savefig(fp, dpi=110); plt.close(fig)
        return fp

    # --- 5) Odak skoru (nicel XAI)
    def focus_scores(self, n_per_class: int = 15) -> pd.DataFrame:
        rows = []
        for mk in self.models:
            o, imgs = self.runs[mk], self.images(mk)
            idxs = []
            for c in range(NUM_CLASSES):
                cand = o.index[o["y"] == c].values
                idxs += list(self.rng.choice(cand, min(n_per_class, len(cand)), replace=False))
            idxs = [int(i) for i in idxs]
            cams = self.cams_for(mk, idxs, [int(o.loc[i, "pred"]) for i in idxs])
            for i in idxs:
                m = retina_mask(imgs[i]); cam = cams[i]
                ys = np.arange(cam.shape[0])[:, None]
                rows.append(dict(model=mk, idx=i, cls=CLASSES[int(o.loc[i, "y"])], correct=bool(o.loc[i, "pred"] == o.loc[i, "y"]),
                                 focus=focus_score(cam, m),
                                 cam_area=float((cam > 0.5).mean()),
                                 cam_vertical_center=float((cam * ys).sum() / (cam.sum() + 1e-8) / cam.shape[0])))
        fs = pd.DataFrame(rows)
        fs.to_csv(os.path.join(self.out, "focus_scores.csv"), index=False)
        mat = fs.pivot_table(index="model", columns="cls", values="focus").reindex(columns=CLASSES)
        mat.columns = NAMES
        fig, axes = plt.subplots(1, 2, figsize=(15, 0.5 * len(mat) + 2), gridspec_kw={"width_ratios": [3, 1]})
        import seaborn as sns
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, linewidths=2, linecolor="white", ax=axes[0])
        axes[0].set_title("Odak skoru: Grad-CAM enerjisinin retina dokusu üzerindeki oranı", color=INK, loc="left")
        axes[0].set_xlabel(""); axes[0].set_ylabel("")
        cm = fs.groupby(["model", "correct"])["focus"].mean().unstack().reindex(mat.index)
        cm = cm.rename(columns={True: "doğru", False: "yanlış"})
        y = np.arange(len(cm))
        if "doğru" in cm:
            axes[1].barh(y - 0.2, cm["doğru"], 0.38, color="#257de0", label="doğru tahmin")
        if "yanlış" in cm:
            axes[1].barh(y + 0.2, cm["yanlış"], 0.38, color="#f47230", label="yanlış tahmin")
        axes[1].set_yticks(y); axes[1].set_yticklabels(cm.index); axes[1].invert_yaxis()
        axes[1].set_xlim(0, 1); axes[1].legend(frameon=False, fontsize=8, loc="lower right")
        axes[1].set_title("Doğru vs yanlış tahminde odak", color=INK, loc="left")
        fig.tight_layout(); fig.savefig(os.path.join(self.out, "focus_scores.png"), dpi=130); plt.close(fig)
        return fs

    # --- 6) Hata analizi
    def error_analysis(self, mk: str, max_figs: int = 40) -> pd.DataFrame:
        o, imgs = self.runs[mk], self.images(mk)
        qual = pd.DataFrame([image_quality(imgs[i]) for i in o.index], index=o.index)
        o = o.join(qual)
        sh_lo, nz_hi = qual["sharpness"].quantile(0.10), qual["noise"].quantile(0.90)
        err = o[o["pred"] != o["y"]].copy()
        out_dir = os.path.join(self.out, mk, "errors"); os.makedirs(out_dir, exist_ok=True)
        if err.empty:
            print(f"[{mk}] hatalı tahmin yok."); return err
        cams = self.cams_for(mk, err.index.tolist(), err["pred"].astype(int).tolist())
        rows = []
        for i, r in err.iterrows():
            P = r["P"]; top = np.argsort(P)[::-1]
            fsc = focus_score(cams[i], retina_mask(imgs[i]))
            if r["sharpness"] < sh_lo or r["noise"] > nz_hi:
                etype = "düşük görüntü kalitesi"
            elif r["conf"] < 0.6 and int(r["y"]) in top[:2]:
                etype = "benzer patoloji (kararsız)"
            else:
                etype = "yüksek güvenli hata (atipik / olası etiket hatası)"
            rows.append(dict(idx=i, file=self.df.loc[i, "file"], patient_id=self.df.loc[i, "patient_id"], fold=int(r["fold"]),
                             true=CLASSES[int(r["y"])], pred=CLASSES[int(r["pred"])], confidence=r["conf"],
                             p_true=r["p_true"], second=CLASSES[top[1]], focus=fsc, off_target=fsc < 0.5,
                             sharpness=r["sharpness"], noise=r["noise"], mean_intensity=r["mean_intensity"],
                             error_type=etype))
        e = pd.DataFrame(rows).sort_values("confidence", ascending=False)
        e.to_csv(os.path.join(self.out, mk, "errors.csv"), index=False)

        # tek tek hata kartları (en yüksek güvenli hatalardan başlayarak)
        for _, r in e.head(max_figs).iterrows():
            i = int(r["idx"]); P = self.runs[mk].loc[i, "P"]
            fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
            ax[0].imshow(imgs[i], cmap="gray"); ax[0].set_title(f"Gerçek: {NAMES[CLASSES.index(r['true'])]}")
            ax[1].imshow(cams[i], cmap="jet", vmin=0, vmax=1); ax[1].set_title(f"Grad-CAM ({NAMES[CLASSES.index(r['pred'])]})")
            ax[2].imshow(overlay(imgs[i], cams[i])); ax[2].set_title(f"odak={r['focus']:.2f}")
            for a in ax[:3]:
                a.axis("off")
            top3 = np.argsort(P)[::-1][:3]
            ax[3].barh([NAMES[t] for t in top3][::-1], P[top3][::-1],
                       color=[CLASS_COLORS[CLASSES[t]] for t in top3][::-1], height=0.6)
            ax[3].set_xlim(0, 1); ax[3].set_title("İlk 3 olasılık")
            fig.suptitle(f"{mk} | {r['file']} | {r['error_type']} | keskinlik={r['sharpness']:.0f} gürültü={r['noise']:.1f}",
                         fontsize=10, color=INK)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(os.path.join(out_dir, f"{r['true']}_as_{r['pred']}_{r['confidence']:.2f}_{r['file']}.png"), dpi=100)
            plt.close(fig)

        # özet grafik
        fig, ax = plt.subplots(1, 4, figsize=(20, 4.2))
        corr = o["pred"] == o["y"]
        bins = np.linspace(0, 1, 21)
        ax[0].hist(o.loc[corr, "conf"], bins=bins, color="#257de0", alpha=0.8, label="doğru")
        ax[0].hist(o.loc[~corr, "conf"], bins=bins, color="#f47230", alpha=0.8, label="yanlış")
        ax[0].set_title("Güven skoru dağılımı", loc="left"); ax[0].legend(frameon=False); ax[0].set_xlabel("güven")
        for a, col, t in [(ax[1], "sharpness", "Keskinlik (Laplacian varyansı)"), (ax[2], "noise", "Gürültü düzeyi")]:
            a.boxplot([o.loc[corr, col], o.loc[~corr, col]], widths=0.5)
            a.set_xticks([1, 2]); a.set_xticklabels(["doğru", "yanlış"])
            a.set_title(t, loc="left")
        pairs = (e["true"].map(CLASS_DISPLAY) + " → " + e["pred"].map(CLASS_DISPLAY)).value_counts().head(10)[::-1]
        ax[3].barh(pairs.index, pairs.values, color="#257de0", height=0.6)
        ax[3].set_title("En sık karışan sınıf çiftleri (gerçek → tahmin)", loc="left")
        fig.suptitle(f"{mk} — hata analizi ({len(e)} hata / {len(o)} görüntü). Hata tipleri: " +
                     ", ".join(f"{k}: {v}" for k, v in e["error_type"].value_counts().items()), color=INK, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(self.out, mk, "error_analysis.png"), dpi=120); plt.close(fig)
        return e

    # --- 7) Tüm modellerin yanıldığı görüntüler
    def hard_cases_all_models(self, max_n: int = 12) -> Optional[str]:
        common = set.intersection(*[set(self.runs[m].index) for m in self.models])
        wrong = [i for i in common if all(self.runs[m].loc[i, "pred"] != self.runs[m].loc[i, "y"] for m in self.models)]
        pd.DataFrame({"idx": wrong, "file": [self.df.loc[i, "file"] for i in wrong],
                      "true": [CLASSES[int(self.runs[self.models[0]].loc[i, "y"])] for i in wrong]}
                     ).to_csv(os.path.join(self.out, "hard_cases_all_models.csv"), index=False)
        if not wrong:
            return None
        wrong = wrong[:max_n]
        mk = self.models[0]
        cams = self.cams_for(mk, wrong, [int(self.runs[mk].loc[i, "pred"]) for i in wrong])
        cols = min(6, len(wrong)); rows = int(np.ceil(len(wrong) / cols))
        fig, axes = plt.subplots(rows * 2, cols, figsize=(2.8 * cols, 5.2 * rows), squeeze=False)
        for k, i in enumerate(wrong):
            r, c = 2 * (k // cols), k % cols
            preds = pd.Series([NAMES[int(self.runs[m].loc[i, "pred"])] for m in self.models]).value_counts()
            axes[r, c].imshow(self.images(mk)[i], cmap="gray")
            axes[r, c].set_title(f"Gerçek {NAMES[int(self.runs[mk].loc[i, 'y'])]}\nçoğunluk: {preds.index[0]} ({preds.iloc[0]}/{len(self.models)})", fontsize=8)
            axes[r + 1, c].imshow(overlay(self.images(mk)[i], cams[i])); axes[r + 1, c].set_title(mk, fontsize=8)
        for a in axes.flat:
            a.axis("off")
        fig.suptitle("Tüm modellerin yanıldığı görüntüler — etiket/görüntü kalitesi incelemesi için aday", color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fp = os.path.join(self.out, "hard_cases_all_models.png"); fig.savefig(fp, dpi=110); plt.close(fig)
        return fp

    # --- hepsi
    def run_all(self, method_models: Optional[List[str]] = None, error_fig_limit: int = 40) -> None:
        for mk in self.models:
            print(f"[XAI] {mk}")
            self.class_gallery(mk); self.normal_vs_disease(mk); self.error_analysis(mk, error_fig_limit)
        for mk in (method_models or self.models[:2]):
            self.method_comparison(mk)
        if len(self.models) > 1:
            self.cross_model("easy"); self.cross_model("hard"); self.hard_cases_all_models()
        self.focus_scores()
        print(f"[ok] XAI çıktıları: {self.out}")
