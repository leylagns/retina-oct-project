"""Tek komutla tüm akış (bilgisayarda / VS Code terminalinde):

    python run_all.py --quick      # ~10-15 dk: 3 model, 1 fold, 3 epoch -> her şey çalışıyor mu?
    python run_all.py              # tam deney: kayıp deneyi + 8 model x 5 fold + değerlendirme + XAI

Yarıda kesilirse aynı komutu tekrar çalıştırın: biten fold'lar atlanır.
Çıktılar: outputs/metrics/<deney>/ (tablolar, grafikler, report.md) ve outputs/gradcam_results/<deney>/
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows konsolunda Türkçe karakterler
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="OCTDL: veri -> eğitim -> değerlendirme -> XAI")
    ap.add_argument("--quick", action="store_true", help="hızlı deneme (3 model, 1 fold, 3 epoch)")
    ap.add_argument("--models", nargs="+", default=None, help="ör. --models resnet50 convnext_tiny")
    ap.add_argument("--no-ablation", action="store_true", help="WCE/Focal/Sampler deneyini atla (WCE kullanılır)")
    ap.add_argument("--retfound", action="store_true", help="RETFound'u da ekle (HF_TOKEN gerekir, 6 GB'ta yavaş)")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None, help="DataLoader işçi sayısı (Windows varsayılanı 0)")
    ap.add_argument("--max_batch", type=int, default=None, help="GPU'ya sığan en büyük batch (varsayılan: otomatik)")
    ap.add_argument("--eda", action="store_true", help="veri seti keşif grafiklerini outputs/eda altına kaydet")
    ap.add_argument("--skip-xai", action="store_true")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from src.config import DEFAULT_MODELS, Config
    from src.download import get_octdl
    from src.evaluate import compare_experiments, run_evaluation
    from src.train import prepare_data, run_cv
    from src.xai_analysis import XAIAnalyzer

    t0 = time.time()
    root = get_octdl(a.data_dir)
    out = a.output_dir or ("outputs_quick" if a.quick else "outputs")
    cfg = Config(data_root=root, output_dir=out).auto_vram()
    if a.max_batch:
        cfg.max_batch_size = a.max_batch
    if a.workers is not None:
        cfg.num_workers = a.workers
    models = a.models or (["resnet50", "efficientnet_b0", "vit_small"] if a.quick else list(DEFAULT_MODELS))
    if a.retfound and "retfound" not in models:
        models.append("retfound")
    if a.quick:
        cfg.epochs, cfg.patience, cfg.folds_to_run = 3, 3, [0]
    if a.epochs:
        cfg.epochs = a.epochs

    df = prepare_data(cfg)
    if a.eda:
        from src import eda
        eda.SAVE_DIR = os.path.join(out, "eda")
        print(eda.class_table(df).to_string())
        eda.plot_class_distribution(df); eda.plot_metadata(df); eda.sample_grid(df)
        eda.image_stats(df); eda.preprocessing_demo(df); eda.plot_folds(df, cfg.n_folds)
        print(f"[ok] EDA grafikleri: {eda.SAVE_DIR}")

    # 1) Kayıp fonksiyonu deneyi (ResNet50)
    if not a.quick and not a.no_ablation and "resnet50" in models:
        abls = {"main": dict(loss="wce", use_sampler=False),
                "abl_focal": dict(loss="focal", use_sampler=False),
                "abl_sampler": dict(loss="ce", use_sampler=True)}
        for exp, kw in abls.items():
            run_cv(Config(**{**cfg.__dict__, "exp_name": exp, **kw}), ["resnet50"])
        t = compare_experiments(out, list(abls), "resnet50", os.path.join(out, "metrics", "ablation"))
        print(t[["experiment", "macro_f1_mean", "macro_f1_std", "bal_acc_mean", "auc_mean"]].round(3).to_string())
        best = t.sort_values("macro_f1_mean", ascending=False)["experiment"].iloc[0]
        cfg = Config(**{**cfg.__dict__, "exp_name": best, **abls[best]})
        print(f"[seçim] en iyi strateji: {best} (loss={cfg.loss}, sampler={cfg.use_sampler})")

    # 2) Tüm modeller
    run_cv(cfg, models)

    # 3) Değerlendirme
    summary = run_evaluation(cfg, models, ensemble_top_k=3 if len(models) >= 3 else 0)
    print(summary[["model", "macro_f1_mean", "macro_f1_std", "bal_acc_mean", "auc_mean", "ece",
                   "params_m", "ms_per_img"]].round(3).to_string())

    # 4) XAI + hata analizi
    if not a.skip_xai:
        trained = [m for m in summary["model"] if not m.startswith("ensemble")]
        xa = XAIAnalyzer(cfg, df, trained)
        xa.run_all(method_models=trained[:1] if a.quick else trained[:3], error_fig_limit=10 if a.quick else 40)

    print(f"\nBitti ({(time.time() - t0) / 60:.0f} dk).")
    print(f"  Metrikler : {os.path.abspath(os.path.join(out, 'metrics', cfg.exp_name))}  (report.md ile başlayın)")
    print(f"  Grad-CAM  : {os.path.abspath(os.path.join(out, 'gradcam_results', cfg.exp_name))}")
    print(f"  Arayüz    : python app.py --output_dir {out} --exp {cfg.exp_name}")


if __name__ == "__main__":
    main()
