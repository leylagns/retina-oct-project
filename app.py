"""OCT Retina Analiz — Gradio arayüzü (yeniden tasarlanmış sürüm).

Tek bir OCT B-scan yükle -> 7 sınıf tahmini + açıklanabilirlik (Örtme analizi / Grad-CAM / Grad-CAM++ / Score-CAM).

Çalıştırma:
    python app.py --exp abl_sampler                 # yerel: http://127.0.0.1:7860
    python app.py --output_dir <klasör> --exp main --share   # Colab / paylaşım linki

Tahmin = seçilen modelin TÜM fold modellerinin ortalaması (+ yatay çevirme TTA).
"Ensemble" seçeneği en iyi 3 modelin ortalamasını alır.
Isı haritası: varsayılan "Örtme" yöntemi, tahmini veren modellerin KENDİ olasılığından üretilir (parça parça
bulanıklaştır -> olasılık düşüşü). Grad-CAM yöntemleri evrişimsel bir modelden (tercihen ConvNeXt-T) üretilir.
Her haritada "sadakat testi" yapılır: haritanın en önemli %20'si bulanıklaştırılıp güvenin ne kadar düştüğü ölçülür.
"""
from __future__ import annotations

import argparse
import glob
import html
import inspect
import os
import time

import cv2
import gradio as gr
import numpy as np
import torch

from src.config import CLASS_DISPLAY, CLASSES, Config
from src.dataset import load_image_cache
from src.model import load_checkpoint
from src.xai_analysis import CamEngine, focus_score, overlay, retina_mask, to_tensor

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
DESC = {"AMD": "Yaşa bağlı makula dejenerasyonu", "DME": "Diyabetik makula ödemi", "ERM": "Epiretinal membran",
        "NO": "Normal retina", "RAO": "Retinal arter tıkanıklığı", "RVO": "Retinal ven tıkanıklığı",
        "VID": "Vitreomaküler arayüz hastalığı"}
# Rapordaki hastalık açıklamaları: genel bilgidir, görüntüde tek tek saptanmış bulgular değildir.
# "what" ayrıca sayfadaki "Sınıflar ve renk kodları" bölümünde gösterilir.
INFO_FIELDS = [("what", "Nedir?"), ("oct", "OCT'de tipik görünüm"), ("care", "Öneri")]
DISEASE_INFO = {
    "AMD": dict(what="Keskin görmeyi sağlayan makulanın yaşla birlikte hasar görmesidir.",
                oct="Pigment epiteli altında drusen birikintileri; yaş tipte retina içi veya altı sıvı.",
                care="Göz hekimi takibi; yaş tipte göz içi enjeksiyon tedavisi gerekebilir."),
    "DME": dict(what="Diyabetin retina damarlarına zarar vermesiyle makulada sıvı birikmesidir.",
                oct="Retinada kalınlaşma ve retina içinde kistik sıvı boşlukları.",
                care="Kan şekeri ve tansiyon kontrolü; göz hekimi değerlendirmesi."),
    "ERM": dict(what="Retinanın iç yüzeyinde ince bir zar oluşmasıdır; makulayı çekip kırıştırabilir.",
                oct="Retina yüzeyinde parlak ince bir hat, kırışıklık ve foveal çukurda silinme.",
                care="Hafif olgularda takip; görme belirgin bozulursa cerrahi değerlendirilebilir."),
    "NO": dict(what="Retina katmanlarının düzenli, foveal çukurun korunmuş olduğu görünümdür.",
               care="Bu sonuç gözün tamamen sağlıklı olduğunu göstermez; şikâyet varsa göz muayenesi gerekir."),
    "RAO": dict(what="Retinayı besleyen atardamarın veya bir dalının tıkanmasıdır.",
                oct="Erken dönemde iç retinada parlaklık artışı ve kalınlaşma, geç dönemde incelme.",
                care="Ani görme kaybı acil bir durumdur; hemen acil servise başvurulmalıdır."),
    "RVO": dict(what="Retinadan kanı taşıyan toplardamarın veya bir dalının tıkanmasıdır.",
                oct="Retina içinde kistik sıvı, makulada kalınlaşma ve bazen retina altı sıvı.",
                care="Ani görme kaybında gecikmeden göz muayenesi; tansiyon ve diyabet kontrolü."),
    "VID": dict(what="Göz içini dolduran vitreus jelinin makulaya yapışık kalıp onu çekmesidir.",
                oct="Foveaya yapışık vitreus bandı, foveada çekilme veya makula deliği.",
                care="Hafif olgularda takip; ilerleyen çekinti veya delikte cerrahi değerlendirilebilir."),
}
COLOR = {"AMD": "#F5A524", "DME": "#4F8CFF", "ERM": "#B072FF", "NO": "#22C55E",
         "RAO": "#F2555A", "RVO": "#EC5FB0", "VID": "#22C3D6"}
PRETTY = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "mobilenetv3": "MobileNetV3-L",
          "efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3", "convnext_tiny": "ConvNeXt-T",
          "swin_tiny": "Swin-T", "vit_small": "ViT-S", "retfound": "RETFound"}
OCCLUSION = "Örtme"
METHODS = [OCCLUSION, "Grad-CAM", "Grad-CAM++", "Score-CAM"]
# Grad-CAM için tercih sırası: evrişimsel modeller son katmanda uzamsal bilgi taşır; ViT/Swin'de Grad-CAM zayıftır
CAM_PREF = ["convnext_tiny", "densenet121", "resnet50", "efficientnet_b3", "efficientnet_b0", "mobilenetv3",
            "swin_tiny", "vit_small", "retfound"]
OCC_PATCH, OCC_STRIDE, OCC_BLUR = 32, 16, 8   # 224x224 üzerinde örtme parçası, adım ve bulanıklık (sigma)
FAITH_TOP = 0.20                               # sadakat testinde bulanıklaştırılan en önemli alan oranı
ENSEMBLE = "__ensemble__"
DISPLAY_MAX = 900  # ekranda gösterilen görüntünün en uzun kenarı (px)


def pretty(mk: str) -> str:
    return PRETTY.get(mk, mk)


def esc(s) -> str:
    return html.escape(str(s))


# ---------------------------------------------------------------------------
# Model keşfi ve metrikler
# ---------------------------------------------------------------------------
def available_models(cfg: Config):
    keys = set()
    for p in glob.glob(os.path.join(cfg.runs_dir, "*", "fold*", "best_model.pth")):
        keys.add(os.path.basename(os.path.dirname(os.path.dirname(p))))
    return sorted(keys)


def load_metrics(cfg: Config) -> dict:
    """outputs/metrics/<exp>/model_comparison.csv varsa model başına özet metrikleri döndürür."""
    fp = os.path.join(cfg.output_dir, "metrics", cfg.exp_name, "model_comparison.csv")
    if not os.path.exists(fp):
        return {}
    try:
        import pandas as pd
        df = pd.read_csv(fp)
        return {str(r["model"]): r.to_dict() for _, r in df.iterrows()}
    except Exception as e:  # bozuk / eski csv arayüzü durdurmasın
        print(f"[uyarı] {fp} okunamadı: {e}")
        return {}


def pct(p, digits=2, max_digits=6):
    """Olasılığı yüzde olarak YUVARLAMADAN yazar (kesme). %99,996 -> "99.99%", asla yanlışlıkla "100.00%" olmaz;
    çok küçük değerler 0 yerine gerçek basamaklarıyla gösterilir."""
    v = float(p) * 100.0
    if not np.isfinite(v):
        return "—"
    for d in range(digits, max_digits + 1):
        t = np.floor(v * 10 ** d) / 10 ** d
        if t > 0 or v <= 0:
            return f"{t:.{d}f}%"
    return f"<{10 ** -max_digits:.{max_digits}f}%"


def fnum(v, fmt="{:.3f}"):
    try:
        v = float(v)
        return fmt.format(v) if np.isfinite(v) else "—"
    except (TypeError, ValueError):
        return "—"


# ---------------------------------------------------------------------------
# Veri seti görüntüsünü tanıma (adil test için)
# ---------------------------------------------------------------------------
class DatasetIndex:
    """Yüklenen görüntü OCTDL'den mi? Öyleyse onu TEST olarak ayıran fold'u ve gerçek etiketini verir.
    Böylece tahmin, o görüntüyü eğitimde görmemiş modelle yapılır."""
    SIDE, MAX_DIFF = 64, 1.0   # küçük kopya boyutu; eşleşme için izin verilen ortalama gri farkı

    def __init__(self, cfg: Config):
        self.rows, self.thumbs = None, None
        try:
            import pandas as pd
            df = pd.read_csv(os.path.join(cfg.output_dir, "splits.csv")).sort_values("idx")
            imgs = load_image_cache(df, cfg, 224)
            self.thumbs = np.stack([self._thumb(g) for g in imgs]).astype(np.int16)
            rows = df[["file", "label", "fold"]].copy()
            rows["leak"] = False
            fp = os.path.join(cfg.output_dir, "kopya_goruntuler.csv")   # farklı hasta no ile tekrar eden görüntüler
            if os.path.exists(fp):
                k = pd.read_csv(fp)
                rows["leak"] = rows["file"].isin(set(k.loc[k["sizinti"], "file"]))
            self.rows = rows.to_dict("records")
        except Exception as e:  # liste yoksa arayüz normal çalışmaya devam etsin
            print(f"[uyarı] veri seti listesi okunamadı, adil test modu kapalı: {e}")

    def _thumb(self, g224):
        return cv2.resize(g224, (self.SIDE, self.SIDE), interpolation=cv2.INTER_AREA)

    def find(self, gray):
        if self.rows is None:
            return None
        t = self._thumb(cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)).astype(np.int16)
        d = np.abs(self.thumbs - t).mean((1, 2))
        i = int(d.argmin())
        return dict(self.rows[i]) if d[i] <= self.MAX_DIFF else None


# ---------------------------------------------------------------------------
# Tahmin motoru
# ---------------------------------------------------------------------------
class Predictor:
    def __init__(self, cfg: Config, device: str, models: list, metrics: dict):
        self.cfg, self.device, self.metrics = cfg, device, metrics
        ranked = sorted(models, key=lambda m: -float(metrics.get(m, {}).get("macro_f1_mean", -1) or -1))
        self.models_ranked = ranked
        self.ens_members = ranked[:3] if len(ranked) >= 2 else []
        self.cache: dict = {}    # model_key -> [fold modelleri]
        self.cams: dict = {}     # (model_key, fold) -> CamEngine (hook'lar tekrar tekrar eklenmesin)
        self.dataset = DatasetIndex(cfg)

    # -- yükleme ---------------------------------------------------------------
    def _fold_paths(self, mk):
        return sorted(glob.glob(os.path.join(self.cfg.runs_dir, mk, "fold*", "best_model.pth")))

    def _ensure(self, keys):
        for k in [k for k in self.cache if k not in keys]:   # bellekte yalnızca gerekenler kalsın
            self.cache.pop(k, None)
            self.cams = {ck: v for ck, v in self.cams.items() if ck[0] != k}
        if self.device == "cuda":
            torch.cuda.empty_cache()
        for k in keys:
            if k not in self.cache:
                fps = self._fold_paths(k)
                if not fps:
                    raise gr.Error(f"{k} için checkpoint bulunamadı.")
                self.cache[k] = [load_checkpoint(k, self.cfg, fp, self.device) for fp in fps]
        return [self.cache[k] for k in keys]

    def keys_for(self, choice):
        return list(self.ens_members) if choice == ENSEMBLE else [choice]

    # -- ön işleme -------------------------------------------------------------
    def preprocess(self, image):
        img = np.asarray(image)
        if img.dtype != np.uint8:
            img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        if img.ndim == 3 and img.shape[2] == 4:
            gray = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
        elif img.ndim == 3 and img.shape[2] == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.ndim == 3:
            gray = img[..., 0]
        else:
            gray = img
        gray = np.ascontiguousarray(gray)
        if min(gray.shape[:2]) < 32:
            raise gr.Error("Görüntü çok küçük (en az 32×32 piksel olmalı).")
        if self.cfg.clahe:
            gray = cv2.createCLAHE(self.cfg.clahe_clip, (8, 8)).apply(gray)
        h, w = gray.shape
        s = min(1.0, DISPLAY_MAX / max(h, w))
        disp = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
        return gray, disp

    # -- çalıştır --------------------------------------------------------------
    def run(self, image, choice, method):
        t0 = time.time()
        gray, disp = self.preprocess(image)
        keys = self.keys_for(choice)
        groups = self._ensure(keys)
        known = self.dataset.find(gray)          # veri setinden bir görüntü mü?
        fold = int(known["fold"]) if known else None
        if fold is not None and any(len(ms) <= fold for ms in groups):
            known = fold = None                  # o fold eğitilmemişse normal moda dön
        if fold is not None:                     # yalnızca bu görüntüyü eğitimde görmemiş modeller
            groups = [[ms[fold]] for ms in groups]
        probs = []
        with torch.no_grad():
            for k, ms in zip(keys, groups):
                size = self.cfg.model_cfg(k)["img_size"]
                x = to_tensor(cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA))[None].to(self.device)
                for m in ms:
                    # float64 softmax: float32'de büyük farklar tam 1.0'a doyar; gerçek olasılık korunur
                    p = (torch.softmax(m(x).double(), 1) + torch.softmax(m(torch.flip(x, [3])).double(), 1)) / 2
                    probs.append(p[0].cpu().numpy())
        P = np.mean(probs, axis=0)
        pred = int(P.argmax())

        # --- ısı haritası (224x224 üzerinde) ---
        g224 = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(g224, (0, 0), OCC_BLUR)
        if method == OCCLUSION:
            cam_key = None
            p0, cam = self._occlusion(keys, groups, g224, blur, pred)
        else:
            cam_key = next((k for k in CAM_PREF if k in keys), keys[0])
            size = self.cfg.model_cfg(cam_key)["img_size"]
            g = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
            ck = (cam_key, fold or 0)
            if ck not in self.cams:
                self.cams[ck] = CamEngine(self.cache[cam_key][ck[1]], cam_key, self.device)
            cam = self.cams[ck]([g], [pred], method)[0].astype(np.float32)
            cam = cv2.resize(np.clip(cam, 0, 1), (224, 224), interpolation=cv2.INTER_LINEAR)
            p0 = None
        cam = np.clip(cam, 0, 1).astype(np.float32)
        fs = focus_score(cam, retina_mask(g224))
        faith = self._faithfulness(keys, groups, g224, blur, pred, cam, p0)
        cam_disp = cv2.resize(cam, (disp.shape[1], disp.shape[0]), interpolation=cv2.INTER_CUBIC)
        cam_disp = np.clip(cam_disp, 0, 1)
        n_models = len(probs)
        return dict(P=P, pred=pred, fs=fs, faith=faith, disp=disp, cam=cam_disp, keys=keys, cam_key=cam_key,
                    n_models=n_models, method=method, known=known, secs=time.time() - t0)

    # -- açıklama yardımcıları -------------------------------------------------
    def _prob(self, keys, groups, grays224, cls, bs=64):
        """Tahmini veren modellerin (TTA'sız) ortalama `cls` olasılığı; grays224: N adet 224x224 gri görüntü."""
        out, n = np.zeros(len(grays224), np.float64), 0
        with torch.no_grad():
            for k, ms in zip(keys, groups):
                size = self.cfg.model_cfg(k)["img_size"]
                xs = torch.stack([to_tensor(g if size == 224 else cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA))
                                  for g in grays224])
                for m in ms:
                    for i in range(0, len(xs), bs):
                        xb = xs[i:i + bs].to(self.device)
                        out[i:i + bs] += torch.softmax(m(xb).double(), 1)[:, cls].cpu().numpy()
                    n += 1
        return out / max(n, 1)

    def _occlusion(self, keys, groups, g224, blur, cls):
        """Örtme analizi: her parça bulanıklaştırılır, tahmin edilen sınıfın olasılığındaki düşüş o parçaya yazılır.
        Harita doğrudan modelin kararından ölçüldüğü için Grad-CAM'den daha sadıktır (raporda ViT-S odak 0,41 -> 0,72)."""
        pos = [(y, x) for y in range(0, 224 - OCC_PATCH + 1, OCC_STRIDE) for x in range(0, 224 - OCC_PATCH + 1, OCC_STRIDE)]
        imgs = [g224]
        for y, x in pos:
            im = g224.copy()
            im[y:y + OCC_PATCH, x:x + OCC_PATCH] = blur[y:y + OCC_PATCH, x:x + OCC_PATCH]
            imgs.append(im)
        p = self._prob(keys, groups, imgs, cls)
        p0, drops = p[0], np.maximum(p[0] - p[1:], 0)
        heat, cnt = np.zeros((224, 224), np.float64), np.zeros((224, 224), np.float64)
        for (y, x), d in zip(pos, drops):
            heat[y:y + OCC_PATCH, x:x + OCC_PATCH] += d
            cnt[y:y + OCC_PATCH, x:x + OCC_PATCH] += 1
        heat = cv2.GaussianBlur((heat / np.maximum(cnt, 1)).astype(np.float32), (0, 0), OCC_STRIDE / 2)
        return p0, heat / heat.max() if heat.max() > 0 else heat

    def _faithfulness(self, keys, groups, g224, blur, cls, cam, p0=None):
        """Sadakat testi: haritanın en önemli %20'si bulanıklaştırılır. Doğru bir harita kararın dayandığı
        bölgeyi gösteriyorsa güven belirgin düşer. Karşılaştırma için rastgele %20'lik alan da bulanıklaştırılır."""
        k = int(FAITH_TOP * cam.size)
        top = np.zeros(cam.size, bool); top[np.argsort(-cam.ravel())[:k]] = True; top = top.reshape(cam.shape)
        rnd = np.zeros(cam.size, bool); rnd[np.random.default_rng(0).choice(cam.size, k, replace=False)] = True
        rnd = rnd.reshape(cam.shape)
        a, b = g224.copy(), g224.copy()
        a[top], b[rnd] = blur[top], blur[rnd]
        imgs = ([] if p0 is not None else [g224]) + [a, b]
        p = self._prob(keys, groups, imgs, cls)
        if p0 is None:
            p0, p = p[0], p[1:]
        return dict(p0=float(p0), p_top=float(p[0]), p_rand=float(p[1]), drop=float(p0 - p[0]))


# ---------------------------------------------------------------------------
# HTML parçaları
# ---------------------------------------------------------------------------
METHOD_CHOICES = [
    ("Örtme analizi  ·  en güvenilir (önerilen)", OCCLUSION),
    ("Grad-CAM  ·  hızlı, genel bakış", "Grad-CAM"),
    ("Grad-CAM++  ·  birden fazla lezyonda daha iyi", "Grad-CAM++"),
    ("Score-CAM  ·  en temiz harita, en yavaş", "Score-CAM"),
]

ICON_EYE = ('<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12Z"/>'
            '<circle cx="12" cy="12" r="3"/></svg>')


def topbar_html(n_models, device):
    return f"""
<div class="topbar">
  <div class="brand"><div class="brand-mark">{ICON_EYE.replace('currentColor', '#F6F3EE')}</div>
    <div><div class="brand-name">OCT Retina Analiz</div>
    <div class="brand-sub">OCTDL ile eğitilmiş derin öğrenme modelleri · açıklanabilir yapay zekâ</div></div></div>
</div>
"""


def section(num, title, hint):
    return (f'<div class="sec"><span class="sec-num">{num}</span><div><div class="sec-title">{esc(title)}</div>'
            f'<div class="sec-hint">{esc(hint)}</div></div></div>')


def legend_html():
    rows = "".join(
        f'<div class="lg-item"><span class="dot" style="background:{COLOR[c]}"></span>'
        f'<div><b>{esc(CLASS_DISPLAY[c])}</b><span>{esc(DESC[c])}</span><span>{esc(DISEASE_INFO[c]["what"])}</span></div></div>' for c in CLASSES)
    return f'<div class="legend">{rows}</div>'


GUIDE = """
<div class="guide">
  <div><b>Güven</b><span>Modelin tahmin ettiği sınıfa verdiği olasılık. %80 ve üstü yüksek, %50'nin altı düşük sayılır.</span></div>
  <div><b>Fark</b><span>En olası iki sınıf arasındaki olasılık farkı. Fark küçükse model iki tablo arasında kararsızdır.</span></div>
  <div><b>Odak skoru</b><span>Isı haritasının yüzde kaçının retina dokusu üzerinde olduğu (0–1). 0.8 ve üstü iyi; düşükse model arka plana bakıyor olabilir.</span></div>
  <div><b>Sadakat testi</b><span>Haritanın en önemli gösterdiği %20'lik alan bulanıklaştırılınca güvenin kaç puan düştüğü. Düşüş büyükse harita kararın dayandığı yeri doğru gösteriyor.</span></div>
  <div><b>Isı haritası</b><span>Kırmızı/sarı bölgeler kararı en çok etkileyen alanlar, mavi bölgeler etkisiz alanlardır.</span></div>
</div>
"""

EMPTY_RESULT = f"""
<div class="res empty">
  <div class="empty-mark">{ICON_EYE}</div>
  <div class="empty-title">Henüz analiz yapılmadı</div>
  <div class="empty-sub">Soldaki <b>1. adımdan</b> bir OCT görüntüsü yükleyin ya da aşağıdaki örneklerden birine tıklayın.
  Sonuç, olasılıklar ve ısı haritası burada görünecek.</div>
</div>
"""

EMPTY_PROBS = ('<div class="probs"><div class="probs-head"><span>Sınıf olasılıkları</span><em>Tüm sınıflar, büyükten küçüğe</em></div>'
               '<div class="muted">Analizden sonra burada görünecek.</div></div>')


def test_note_html(r):
    """Veri setinden gelen görüntüde gerçek etiketi ve tahminin doğru olup olmadığını gösterir."""
    k = r.get("known")
    if not k:
        return ""
    ok = k["label"] == CLASSES[r["pred"]]
    return (f'<div class="res-note"><span class="dot" style="background:{"#16A34A" if ok else "#DC2626"}"></span>'
            f'<div><b>{"Doğru tahmin" if ok else "Yanlış tahmin"} · Gerçek etiket: {esc(CLASS_DISPLAY[k["label"]])}</b><br>'
            f'Test modu: {esc(k["file"])} veri setinden tanındı. '
            + ("Bu hastanın görüntüleri veri setinde başka bir hasta numarasıyla da var; model onları eğitimde görmüş olabilir, "
               "bu yüzden adil bir test değildir." if k.get("leak") else
               f'Yalnızca onu eğitimde görmemiş fold {k["fold"]} modeli kullanıldı.') + '</div></div>')


def result_html(r, choice_label):
    P, pred = r["P"], r["pred"]
    c = CLASSES[pred]
    conf = float(P[pred])
    level, lvl = (("Yüksek güven", "hi") if conf >= 0.8 else ("Orta güven", "mid") if conf >= 0.5 else ("Düşük güven", "lo"))
    fs, fa = r["fs"], r["faith"]
    lvl_txt, col = faith_text(fa, fs)
    runner = int(np.argsort(-P)[1])
    margin = float(P[pred] - P[runner])
    return f"""
<div class="res" style="--c:{COLOR[c]}">
  <div class="res-band">
    <div class="res-id">
      <div class="res-eyebrow">Modelin tahmini</div>
      <div class="res-class">{esc(CLASS_DISPLAY[c])}</div>
      <div class="res-desc">{esc(DESC[c])}</div>
    </div>
    <div class="res-conf">
      <div class="conf-num">{pct(conf)}</div>
      <div class="conf-bar"><i style="width:{conf * 100:.1f}%"></i></div>
      <span class="pill {lvl}">{level}</span>
    </div>
  </div>
  <div class="res-stats">
    <div><span>İkinci olasılık</span><b>{esc(CLASS_DISPLAY[CLASSES[runner]])} · {pct(P[runner])}</b></div>
    <div><span>İki sınıf arası fark</span><b>{pct(margin)}</b></div>
    <div><span>Odak skoru</span><b>{fs:.2f}</b></div>
    <div><span>Sadakat testi</span><b>−{fa["drop"] * 100:.1f} puan</b></div>
    <div><span>Analiz süresi</span><b>{r['secs']:.1f} sn</b></div>
  </div>
  <div class="res-note"><span class="dot" style="background:{col}"></span>{esc(lvl_txt)}</div>
  {test_note_html(r)}
  <div class="res-foot">{esc(choice_label)} · {r['n_models']} model ortalaması + TTA · Isı haritası: {esc(cam_source(r))}</div>
</div>
"""


def probs_html(P, pred):
    rows = []
    for i in np.argsort(-P):
        c = CLASSES[i]
        rows.append(
            f'<div class="prow{" top" if i == pred else ""}"><div class="plabel"><span class="dot" style="background:{COLOR[c]}"></span>'
            f'<b>{esc(CLASS_DISPLAY[c])}</b><span class="pdesc">{esc(DESC[c])}</span></div>'
            f'<div class="pbar"><i style="width:{float(P[i]) * 100:.1f}%;background:{COLOR[c]}"></i></div>'
            f'<div class="pval">{pct(P[i])}</div></div>')
    return ('<div class="probs"><div class="probs-head"><span>Sınıf olasılıkları</span><em>Tüm sınıflar, büyükten küçüğe</em></div>'
            + "".join(rows) + '</div>')


def model_info_html(pr: Predictor, choice):
    if choice == ENSEMBLE:
        names = ", ".join(pretty(m) for m in pr.ens_members)
        m = pr.metrics.get(f"ensemble_top{len(pr.ens_members)}", {})
        return (f'<div class="minfo"><div class="mi-row"><span>Birleştirilen modeller</span><b>{esc(names)}</b></div>'
                f'<div class="mi-row"><span>Macro-F1 (çapraz doğrulama)</span><b>{fnum(m.get("macro_f1_mean")) if m else "—"}</b></div>'
                f'<div class="mi-hint">En yüksek doğruluk için önerilir. Tahmin {len(pr.ens_members)} modelin ortalamasıdır; '
                f'örtme analizi bu modellerin ortak kararından, Grad-CAM ise evrişimsel bir modelden üretilir.</div></div>')
    m = pr.metrics.get(choice, {})
    n = len(pr._fold_paths(choice))
    if not m:
        return (f'<div class="minfo"><div class="mi-row"><span>Fold sayısı</span><b>{n}</b></div>'
                f'<div class="mi-hint">Metrik dosyası bulunamadı (<code>python -m src.evaluate</code> ile üretilebilir).</div></div>')
    return (f'<div class="minfo">'
            f'<div class="mi-row"><span>Macro-F1</span><b>{fnum(m.get("macro_f1_mean"))}</b></div>'
            f'<div class="mi-row"><span>AUC</span><b>{fnum(m.get("auc_mean"))}</b></div>'
            f'<div class="mi-row"><span>Doğruluk</span><b>{fnum(m.get("accuracy"), "{:.1%}")}</b></div>'
            f'<div class="mi-row"><span>Fold / parametre</span><b>{n} · {fnum(m.get("params_m"), "{:.1f} M")}</b></div></div>')


# ---------------------------------------------------------------------------
# Rapor (PDF, tek sayfa A4)
# ---------------------------------------------------------------------------
def cam_source(r):
    if r["method"] == OCCLUSION:
        return f"Örtme analizi ({r['n_models']} modelin ortak kararı)"
    return f"{r['method']} ({pretty(r['cam_key'])})"


def faith_text(fa, fs):
    """Isı haritasının güvenilirliğini sadakat testine (asıl ölçüt) ve odak skoruna göre yorumlar."""
    d = fa["drop"]
    # Test TTA'sız (yatay çevirmesiz) olasılıkla yapılır; bu yüzden başlangıç güveni karttakinden biraz farklı olabilir.
    msg = (f"Haritanın en önemli %20'si bulanıklaşınca güven (çevirmesiz) {pct(fa['p0'])} → {pct(fa['p_top'])} "
           f"(rastgele %20: {pct(fa['p_rand'])}). ")
    # Ölçüt: önemli bölgeden sonra kalan güven, rastgele bölgeden sonra kalanın yarısından az mı?
    if d >= 0.3 and fa["p_top"] < 0.5 * fa["p_rand"]:
        return msg + "Harita kararın dayandığı bölgeyi gösteriyor.", "#16A34A"
    if d >= 0.1 and fa["p_top"] < fa["p_rand"]:
        return msg + "Harita kısmen güvenilir; dikkatle yorumlayın.", "#D97706"
    return msg + ("Model bu görüntüde tek bir bölgeye bağlı değil; harita kararı açıklamıyor olabilir."
                  if fs >= 0.6 else "Harita kararı açıklamıyor olabilir; sonucu dikkatle yorumlayın."), "#DC2626"


def focus_text(fs):
    return ("Isı haritası büyük ölçüde retina dokusu üzerinde; açıklama güvenilir görünüyor." if fs >= 0.8 else
            "Isı haritasının bir kısmı doku dışında; sonucu dikkatle yorumlayın." if fs >= 0.6 else
            "Model doku dışındaki bölgelere de bakıyor; sonuç güvenilir olmayabilir.")


def make_report(r, choice_label, heat_rgb):
    import tempfile
    import textwrap
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    P, pred = r["P"], r["pred"]
    c = CLASSES[pred]
    ink, muted, line = "#111827", "#6B7280", "#E5E7EB"
    fig = Figure(figsize=(8.27, 11.69), dpi=150, facecolor="white")
    L, R = .07, .93

    def put(x, y, s, size=9, color=ink, **kw):
        fig.text(x, y, s, fontsize=size, color=color, va="top", **kw)

    def rule(y):
        fig.add_artist(Line2D([L, R], [y, y], color=line, lw=.8))

    put(L, .967, "OCT Retina Analiz Raporu", 16, weight="bold")
    put(R, .963, time.strftime("%d.%m.%Y %H:%M"), 9, muted, ha="right")
    rule(.937)

    # Sonuç özeti
    put(L, .925, "Modelin tahmini", 8.5, muted)
    put(L, .910, CLASS_DISPLAY[c], 20, COLOR[c], weight="bold")
    put(L, .880, DESC[c], 10)
    for x, k, v in ((.46, "Güven", pct(P[pred])), (.58, "Odak skoru", f"{r['fs']:.2f}"),
                    (.72, "Model", textwrap.fill(choice_label, 24))):
        put(x, .925, k, 8.5, muted); put(x, .910, v, 10.5, weight="bold")
    put(.46, .880, f"Isı haritası: {cam_source(r)}"
        + (f"  ·  Gerçek etiket: {CLASS_DISPLAY[r['known']['label']]}" if r.get("known") else ""), 8.5, muted)

    # Görüntüler (alan, görüntünün en-boy oranına göre ayarlanır)
    ih, iw = r["disp"].shape[:2]
    img_h = min(.42 * 8.27 / 11.69 * ih / iw, .24)
    top = .833 - img_h - .012
    heat = heat_rgb if heat_rgb.dtype == np.uint8 else (heat_rgb * 255).astype(np.uint8)
    for x, title, im in ((L, "İşlenmiş görüntü (CLAHE)", np.repeat(r["disp"][..., None], 3, 2)), (.51, "Isı haritası", heat)):
        put(x, .850, title, 9.5, weight="bold")
        ax = fig.add_axes([x, .833 - img_h, .42, img_h]); ax.imshow(im); ax.set_anchor("N"); ax.axis("off")
    ft, fc = faith_text(r["faith"], r["fs"])
    put(L, top, textwrap.fill("Sadakat testi: " + ft, 120), 8.5, "#B91C1C" if fc == "#DC2626" else muted)

    # Olasılıklar
    put(L, top - .035, "Sınıf olasılıkları", 11, weight="bold")
    ax = fig.add_axes([.15, top - .190, .76, .130])
    order = np.argsort(P)
    ax.barh([CLASS_DISPLAY[CLASSES[i]] for i in order], P[order], color=[COLOR[CLASSES[i]] for i in order], height=.65)
    for yy, i in enumerate(order):
        ax.text(P[i] + .01, yy, pct(P[i]), va="center", fontsize=8)
    ax.set_xlim(0, 1.08); ax.set_xticks([]); ax.tick_params(axis="y", length=0, labelsize=8.5)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    rule(top - .208)

    # Hastalık açıklaması
    put(L, top - .222, f"Hastalık açıklaması: {DESC[c]}" if c != "NO" else "Sonuç açıklaması: Normal retina", 12, weight="bold")
    put(L, top - .244, "Tahmin edilen sınıf hakkında genel bilgidir; bu görüntüde tek tek saptanmış bulguları göstermez.", 8, muted)
    y, step = top - .270, .0148
    info = DISEASE_INFO[c]
    for key, title in INFO_FIELDS:
        if key not in info:
            continue
        body = textwrap.wrap(info[key], 80)
        put(L, y, title, 9, COLOR[c] if c != "NO" else "#15803D", weight="bold")
        for k, ln in enumerate(body):
            put(.28, y - k * step, ln, 9)
        y -= max(len(body), 1) * step + .011

    rule(.058)
    put(L, .048, "Araştırma ve eğitim amaçlıdır; klinik tanı aracı değildir. Tanı ve tedavi için göz hekimine başvurun.", 8.5, muted)
    out = os.path.join(tempfile.mkdtemp(prefix="oct_rapor_"), f"oct_rapor_{CLASS_DISPLAY[c]}_{time.strftime('%Y%m%d_%H%M%S')}.pdf")
    fig.savefig(out)
    return out


def find_examples(cfg: Config, per_class: int = 1):
    """data_root altında her sınıftan örnek görüntü varsa döndürür (yoksa boş liste)."""
    ex = []
    for c in CLASSES:
        fs = []
        for ext in ("png", "jpg", "jpeg", "tif", "tiff", "bmp"):
            fs += glob.glob(os.path.join(cfg.data_root, c, "**", f"*.{ext}"), recursive=True)
        ex += sorted(fs)[:per_class]
    return ex


# ---------------------------------------------------------------------------
# Tema + CSS  (açık, "klinik kâğıt" görünümü)
# ---------------------------------------------------------------------------
INK, MUTED, LINE, BG, CARD, ACC = "#16213A", "#667085", "#E6E1D8", "#F6F3EE", "#FFFFFF", "#3E4CD8"


def make_theme():
    indigo = gr.themes.Color(c50="#EEF0FF", c100="#E0E3FF", c200="#C6CBFF", c300="#A3AAFB", c400="#7F87F2",
                             c500="#5C66E6", c600="#3E4CD8", c700="#3440B8", c800="#2C3594", c900="#262E75",
                             c950="#171C47")
    t = gr.themes.Base(primary_hue=indigo, neutral_hue=gr.themes.colors.stone, radius_size=gr.themes.sizes.radius_lg,
                       font=[gr.themes.GoogleFont("Plus Jakarta Sans"), "ui-sans-serif", "system-ui", "sans-serif"])
    v = dict(
        body_background_fill=BG, body_text_color=INK, body_text_color_subdued=MUTED,
        background_fill_primary=CARD, background_fill_secondary="#FBFAF7",
        block_background_fill=CARD, block_border_color=LINE, block_border_width="1px",
        block_label_background_fill=CARD, block_label_text_color=MUTED, block_title_text_color=INK,
        block_label_border_color=LINE, block_info_text_color=MUTED, border_color_primary=LINE, border_color_accent=ACC,
        input_background_fill="#FBFAF7", input_border_color=LINE, input_border_color_focus=ACC,
        input_placeholder_color="#98A2B3", color_accent=ACC, color_accent_soft="#EEF0FF",
        button_primary_background_fill=ACC, button_primary_background_fill_hover="#3440B8",
        button_primary_text_color="#FFFFFF", button_primary_border_color=ACC,
        button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_hover="#F2EFE9",
        button_secondary_text_color=INK, button_secondary_border_color="#D6D0C4",
        checkbox_label_background_fill="#FBFAF7", checkbox_label_background_fill_selected="#EEF0FF",
        checkbox_label_border_color=LINE, checkbox_label_border_color_selected=ACC,
        checkbox_label_text_color=INK, checkbox_label_text_color_selected=INK,
        checkbox_background_color="#FFFFFF", checkbox_border_color="#C9C2B5",
        checkbox_background_color_selected=ACC, checkbox_border_color_selected=ACC,
        slider_color=ACC, shadow_drop="none", shadow_drop_lg="none", block_shadow="none",
        panel_background_fill=CARD, panel_border_color=LINE, link_text_color=ACC, loader_color=ACC,
        table_even_background_fill=CARD, table_odd_background_fill="#FBFAF7",
    )
    full = {}
    for k, val in v.items():
        full[k] = val
        full[k + "_dark"] = val
    return t.set(**{k: val for k, val in full.items() if hasattr(t, k)})


CSS = """
.gradio-container{max-width:1320px!important;margin:0 auto!important;padding:20px 24px 34px!important;background:#F6F3EE!important}
body,gradio-app{background:#F6F3EE!important;color:#16213A}
footer{display:none!important}
.flush{padding:0!important;border:none!important;background:transparent!important;box-shadow:none!important}
/* üst bar */
.topbar{display:flex;justify-content:space-between;align-items:center;gap:18px;flex-wrap:wrap;padding:6px 2px 16px;margin-bottom:8px;border-bottom:1px solid #E6E1D8}
.brand{display:flex;gap:14px;align-items:center}
.brand-mark{width:46px;height:46px;border-radius:14px;display:grid;place-items:center;background:#16213A;color:#F6F3EE}
.brand-name{font-size:24px;font-weight:800;letter-spacing:-.02em;color:#16213A}
.brand-sub{font-size:13.5px;color:#667085}
.chips{display:flex;gap:8px;flex-wrap:wrap}
.chip{font-size:12.5px;font-weight:600;padding:6px 12px;border-radius:999px;background:#FFFFFF;border:1px solid #E6E1D8;color:#16213A}
.chip.dev{background:#16213A;color:#F6F3EE;border-color:#16213A}
.howto{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:16px 0 4px}
.hstep{display:flex;gap:12px;align-items:flex-start;padding:12px 14px;border-radius:14px;background:#EFEBE3}
.hstep b{flex:none;width:26px;height:26px;border-radius:50%;display:grid;place-items:center;background:#3E4CD8;color:#fff;font-size:13px}
.hstep strong{display:block;font-size:14px;color:#16213A}.hstep span{font-size:12.5px;color:#667085;line-height:1.45}
/* yan panel */
.side{background:#FFFFFF!important;border:1px solid #E6E1D8!important;border-radius:22px!important;padding:18px!important;gap:12px!important}
.main{gap:14px!important}
.sec{display:flex;gap:12px;align-items:flex-start;margin-top:4px}
.sec-num{flex:none;width:28px;height:28px;border-radius:9px;display:grid;place-items:center;font-weight:800;font-size:13px;background:#16213A;color:#F6F3EE}
.sec-title{font-weight:700;font-size:15px;color:#16213A}.sec-hint{font-size:12.5px;color:#667085;line-height:1.45}
.minfo{border:1px dashed #D6D0C4;border-radius:12px;padding:10px 12px!important;background:#FBFAF7}
.mi-row{display:flex;justify-content:space-between;gap:12px;font-size:13px;color:#667085;padding:2px 0}
.mi-row b{color:#16213A;font-variant-numeric:tabular-nums;text-align:right}
.mi-hint{font-size:12px;color:#667085;margin-top:6px;line-height:1.45}
/* tuşlar */
.actions{gap:10px!important}
.actions button{min-height:52px;font-size:15px!important;font-weight:700!important;border-radius:14px!important}
.btn-hints{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:-4px}
.btn-hints div{font-size:12px;color:#667085;line-height:1.4;padding:0 4px}
.actions button.secondary,button.dl-btn,.dl-btn button{background:#FFFFFF!important;border:1px solid #D6D0C4!important;color:#16213A!important}
.actions button.secondary:hover,button.dl-btn:hover{background:#F2EFE9!important}
button.dl-btn,.dl-btn button{min-height:48px;border-radius:14px!important;font-weight:700!important;width:100%}
button.dl-btn:disabled,.dl-btn button:disabled{opacity:.55}
/* sonuç */
.res{background:#FFFFFF;border:1px solid #E6E1D8;border-radius:22px;overflow:hidden}
.res-band{display:flex;justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap;padding:22px 24px!important;
  background:linear-gradient(90deg,color-mix(in srgb,var(--c) 14%,#fff),#fff 70%);border-left:6px solid var(--c)}
.res-eyebrow{font-size:12px;font-weight:700;letter-spacing:.08em;text-transform:uppercase;color:#667085}
.res-class{font-size:40px;font-weight:800;letter-spacing:-.03em;color:#16213A;line-height:1.1}
.res-desc{font-size:15px;color:#344054}
.res-conf{min-width:220px;text-align:right}
.conf-num{font-size:34px;font-weight:800;color:#16213A;font-variant-numeric:tabular-nums}
.conf-bar{height:8px;border-radius:9px;background:#EFEBE3;margin:6px 0 8px;overflow:hidden}
.conf-bar i{display:block;height:100%;background:var(--c);border-radius:9px}
.pill{display:inline-block;font-size:12px;font-weight:700;padding:4px 11px;border-radius:999px}
.pill.hi{background:#DCFCE7;color:#166534}.pill.mid{background:#FEF3C7;color:#92400E}.pill.lo{background:#FEE2E2;color:#991B1B}
.res-stats{display:grid;grid-template-columns:repeat(5,1fr);border-top:1px solid #E6E1D8}
.res-stats div{padding:12px 18px;border-right:1px solid #E6E1D8}.res-stats div:last-child{border-right:none}
.res-stats span{display:block;font-size:12px;color:#667085}.res-stats b{font-size:15px;color:#16213A;font-variant-numeric:tabular-nums}
.res-note{display:flex;gap:9px;align-items:center;padding:11px 20px;font-size:13px;color:#344054;background:#FBFAF7;border-top:1px solid #E6E1D8}
.res-foot{padding:9px 20px 12px;font-size:12px;color:#98A2B3}
.res.empty{display:flex;flex-direction:column;align-items:center;text-align:center;padding:42px 26px!important;border-style:dashed}
.empty-mark{width:60px;height:60px;border-radius:18px;display:grid;place-items:center;background:#EEF0FF;color:#3E4CD8;margin-bottom:12px}
.empty-title{font-weight:800;font-size:18px;color:#16213A;margin-bottom:6px}
.empty-sub{max-width:470px;font-size:13.5px;color:#667085;line-height:1.55}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;flex:none}
/* olasılıklar */
.probs{background:#FFFFFF;border:1px solid #E6E1D8;border-radius:22px;padding:18px 20px!important}
.probs-head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:10px}
.probs-head span{font-weight:700;font-size:15px;color:#16213A}.probs-head em{font-style:normal;font-size:12px;color:#98A2B3}
.prow{display:grid;grid-template-columns:minmax(190px,1.1fr) 2fr 84px;align-items:center;gap:12px;padding:7px 10px;border-radius:10px}
.prow.top{background:#F6F3EE}
.plabel{display:flex;align-items:center;gap:8px;min-width:0}.plabel b{color:#16213A;font-size:13.5px}
.pdesc{color:#98A2B3;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pbar{height:10px;border-radius:9px;background:#EFEBE3;overflow:hidden}.pbar i{display:block;height:100%;border-radius:9px}
.pval{text-align:right;font-variant-numeric:tabular-nums;color:#16213A;font-size:13px;font-weight:600}
.muted{color:#667085;font-size:13.5px}
.viewer{background:#FFFFFF!important;border:1px solid #E6E1D8!important;border-radius:22px!important;padding:14px!important;gap:10px!important}
.view-head{display:flex;justify-content:space-between;align-items:baseline}
.view-head b{font-size:15px;color:#16213A}.view-head span{font-size:12px;color:#98A2B3}
.img-out{border-radius:14px!important;overflow:hidden;background:#0B0F19!important}
.img-out img{object-fit:contain!important}
.scale{display:flex;align-items:center;gap:10px;font-size:12px;color:#667085}
.scale i{flex:1;height:8px;border-radius:9px;background:linear-gradient(90deg,#1E3A8A,#06B6D4,#22C55E,#FACC15,#DC2626)}
/* alt kısım */
.legend{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.lg-item{display:flex;gap:9px;align-items:flex-start;font-size:13px}.lg-item .dot{margin-top:5px}
.lg-item b,.lg-item div span{display:block}.lg-item b{color:#16213A}.lg-item span{color:#667085;font-size:12.5px}
.guide{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.guide div{background:#FBFAF7;border:1px solid #E6E1D8;border-radius:12px;padding:10px 12px}
.guide b{display:block;font-size:13.5px;color:#16213A;margin-bottom:3px}.guide span{font-size:12.5px;color:#667085;line-height:1.45}
.disclaimer{margin-top:6px;font-size:12.5px;color:#98A2B3;text-align:center}
@media (max-width:980px){.howto,.guide,.legend{grid-template-columns:1fr 1fr}.res-stats{grid-template-columns:1fr 1fr}
  .prow{grid-template-columns:110px 1fr 54px}.pdesc{display:none}.res-conf{text-align:left}}
"""


# ---------------------------------------------------------------------------
# Arayüz
# ---------------------------------------------------------------------------
def build_ui(pr: Predictor, device: str, examples=None):
    choices = []
    if pr.ens_members:
        ens_f1 = pr.metrics.get(f"ensemble_top{len(pr.ens_members)}", {}).get("macro_f1_mean")
        lbl = f"Ensemble · en iyi {len(pr.ens_members)} model (önerilen)"
        choices.append((lbl + (f" · F1 {fnum(ens_f1)}" if ens_f1 is not None else ""), ENSEMBLE))
    for m in pr.models_ranked:
        f1 = pr.metrics.get(m, {}).get("macro_f1_mean")
        choices.append((pretty(m) + (f" · F1 {fnum(f1)}" if f1 is not None else ""), m))
    label_of = {v: k for k, v in choices}
    default = ENSEMBLE if pr.ens_members else pr.models_ranked[0]

    with gr.Blocks(**_blocks_kwargs()) as demo:
        st_res = gr.State(None)

        gr.HTML(topbar_html(len(pr.models_ranked), device), elem_classes="flush")

        with gr.Row(equal_height=False):
            # ---------------- Sol: kontrol paneli
            with gr.Column(scale=4, min_width=340, elem_classes="side"):
                gr.HTML(section(1, "Görüntüyü yükle", "PNG/JPG/TIFF OCT B-scan. Sürükle-bırak, tıkla ya da panodan yapıştır. "
                                "Yükleme biter bitmez analiz otomatik başlar."), elem_classes="flush")
                image = gr.Image(type="numpy", show_label=False, sources=["upload", "clipboard"], height=250,
                                 elem_classes="upload-box")
                gr.HTML(section(2, "Model ve açıklama yöntemi", "Değiştirdikten sonra “Analizi başlat” tuşuna bas."),
                        elem_classes="flush")
                model = gr.Dropdown(choices=choices, value=default, label="Sınıflandırma modeli",
                                    info="Tahmini yapan model. Ensemble, en iyi modellerin ortalamasını alır.")
                minfo = gr.HTML(model_info_html(pr, default), elem_classes="flush")
                method = gr.Radio(METHOD_CHOICES, value=OCCLUSION, label="Isı haritası yöntemi",
                                  info="Modelin görüntünün neresine baktığını nasıl hesaplayacağımızı seçer. Tahmini değiştirmez.")
                alpha = gr.Slider(0.1, 0.9, value=0.45, step=0.05, label="Isı haritası yoğunluğu",
                                  info="Sola: OCT görüntüsü daha net. Sağa: renkler daha baskın. Analizi tekrarlamaz.")
                with gr.Row(elem_classes="actions"):
                    clear = gr.Button("↺  Sıfırla", variant="secondary", scale=1)
                    run = gr.Button("▶  Analizi başlat", variant="primary", scale=2)
                gr.HTML('<div class="btn-hints"><div><b>Sıfırla:</b> görüntüyü, sonuçları ve ısı haritasını temizler.</div>'
                        '<div><b>Analizi başlat:</b> seçili model ve yöntemle tahmini ve ısı haritasını yeniden üretir.</div></div>',
                        elem_classes="flush")
                report = gr.DownloadButton("⬇  Raporu indir (PDF)", value=None, interactive=False, variant="secondary",
                                           elem_classes="dl-btn")
                gr.HTML('<div class="btn-hints" style="grid-template-columns:1fr"><div>Tahmini, ısı haritasını, olasılıkları ve '
                        'hastalık açıklamasını tek sayfalık PDF olarak kaydeder. Analizden sonra etkinleşir.</div></div>', elem_classes="flush")

            # ---------------- Sağ: sonuçlar
            with gr.Column(scale=8, min_width=420, elem_classes="main"):
                result = gr.HTML(EMPTY_RESULT, elem_classes="flush")
                with gr.Column(elem_classes="viewer"):
                    gr.HTML('<div class="view-head"><b>Görüntü ve ısı haritası</b>'
                            '<span>Büyütmek için resmin köşesindeki tam ekran tuşunu kullan</span></div>', elem_classes="flush")
                    with gr.Row():
                        orig = gr.Image(label="İşlenmiş görüntü (CLAHE)", interactive=False, height=270, elem_classes="img-out")
                        heat = gr.Image(label="Modelin baktığı bölge", interactive=False, height=270, elem_classes="img-out")
                    gr.HTML('<div class="scale"><span>Etkisiz</span><i></i><span>Kararı en çok etkileyen</span></div>',
                            elem_classes="flush")
                probs = gr.HTML(EMPTY_PROBS, elem_classes="flush")

        if examples:
            gr.HTML(section("★", "Örnek görüntülerle dene", "Veri setinden her sınıftan bir örnek. Tıklayınca yüklenir ve analiz edilir."),
                    elem_classes="flush")
            gr.Examples(examples=[[p] for p in examples], inputs=[image], label="Örnek görüntüler", examples_per_page=7)
        with gr.Accordion("Sonuçlar nasıl okunur?", open=False):
            gr.HTML(GUIDE, elem_classes="flush")
        with gr.Accordion("Sınıflar ve renk kodları", open=False):
            gr.HTML(legend_html(), elem_classes="flush")
        gr.HTML('<div class="disclaimer">Araştırma ve eğitim amaçlıdır; klinik tanı aracı değildir.</div>', elem_classes="flush")

        # ---------------- Olaylar
        def analyze(img, choice, meth, a):
            if img is None:
                raise gr.Error("Önce bir OCT görüntüsü yükleyin.")
            if choice is None:
                raise gr.Error("Bir model seçin.")
            try:
                r = pr.run(img, choice, meth)
            except gr.Error:
                raise
            except torch.cuda.OutOfMemoryError:
                pr.cache.clear(); pr.cams.clear()
                torch.cuda.empty_cache()
                raise gr.Error("GPU belleği yetmedi. Tek bir model seçip tekrar deneyin.")
            except Exception as e:
                import traceback; traceback.print_exc()
                raise gr.Error(f"Analiz sırasında hata: {type(e).__name__}: {e}")
            r["label"] = label_of.get(choice, choice).split(" · ")[0]
            r["alpha"] = a
            h = overlay(r["disp"], r["cam"], 1 - a)
            return (result_html(r, r["label"]), probs_html(r["P"], r["pred"]),
                    np.repeat(r["disp"][..., None], 3, 2), h, r,
                    gr.DownloadButton(value=make_report(r, r["label"], h), interactive=True))

        def re_alpha(r, a):
            if not r:
                return gr.update(), gr.update()
            h = overlay(r["disp"], r["cam"], 1 - a)
            return h, gr.DownloadButton(value=make_report(r, r["label"], h), interactive=True)

        def reset():
            return (None, EMPTY_RESULT, EMPTY_PROBS, None, None, None, gr.DownloadButton(value=None, interactive=False))

        outs = [result, probs, orig, heat, st_res, report]
        ins = [image, model, method, alpha]
        reset_outs = [image, result, probs, orig, heat, st_res, report]
        def auto(img, choice, meth, a):
            if img is None:   # Sıfırla sonrası tetiklenen değişiklik: hiçbir şey yapma
                return (gr.update(),) * len(outs)
            return analyze(img, choice, meth, a)

        run.click(analyze, ins, outs)
        image.change(auto, ins, outs)   # yükleme, panodan yapıştırma ve örnek tıklaması
        image.clear(reset, None, reset_outs)
        clear.click(reset, None, reset_outs)
        alpha.release(re_alpha, [st_res, alpha], [heat, report])
        model.change(lambda c: model_info_html(pr, c), model, minfo)
    return demo


# --- Gradio 4/5/6 uyumluluğu: theme/css 6.x'te launch()'a taşındı -------------
_THEME = None


def _style_kwargs():
    global _THEME
    if _THEME is None:
        _THEME = make_theme()
    return dict(theme=_THEME, css=CSS, title="OCT Retina Analiz")


def _blocks_kwargs():
    params = inspect.signature(gr.Blocks.__init__).parameters
    return {k: v for k, v in _style_kwargs().items() if k in params}


def _launch_kwargs():
    params = inspect.signature(gr.Blocks.launch).parameters
    bk = _blocks_kwargs()
    return {k: v for k, v in _style_kwargs().items() if k in params and k not in bk}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--exp", default="main")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    fp = os.path.join(a.output_dir, "runs", a.exp, "config.json")
    cfg = Config.load(fp) if os.path.exists(fp) else Config(exp_name=a.exp)
    cfg.output_dir, cfg.exp_name = a.output_dir, a.exp
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = available_models(cfg)
    if not models:
        exps = sorted({p.split(os.sep)[-4] for p in glob.glob(os.path.join(a.output_dir, "runs", "*", "*", "fold*", "best_model.pth"))})
        hint = f" Bulunan deneyler: {', '.join(exps)} (ör. --exp {exps[0]})" if exps else " Önce eğitimi çalıştırın (python run_all.py)."
        raise SystemExit(f"{cfg.runs_dir} altında checkpoint yok.{hint}")
    metrics = load_metrics(cfg)
    pr = Predictor(cfg, device, models, metrics)
    print(f"Modeller: {', '.join(pr.models_ranked)} | cihaz: {device}")
    examples = find_examples(cfg)
    if examples:
        print(f"Örnek görüntü: {len(examples)} adet ({cfg.data_root})")
    demo = build_ui(pr, device, examples)
    demo.queue(default_concurrency_limit=1) if "default_concurrency_limit" in inspect.signature(demo.queue).parameters else demo.queue()
    extra = _launch_kwargs()
    if examples and "allowed_paths" in inspect.signature(demo.launch).parameters:
        extra["allowed_paths"] = [os.path.abspath(cfg.data_root)]
    demo.launch(share=a.share, server_name=a.host, server_port=a.port, **extra)


if __name__ == "__main__":
    main()
