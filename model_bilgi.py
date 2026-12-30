"""Eğitilmiş modelleri (.pth) okunabilir bir tablo olarak gösterir.

Kullanım:
    python model_bilgi.py                 # abl_sampler (8 model)
    python model_bilgi.py --exp main      # başka bir deney
    python model_bilgi.py --yukle         # checkpoint'leri gerçekten yükleyip doğrular
"""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--exp", default="abl_sampler")
    ap.add_argument("--yukle", action="store_true", help="her modelin fold0 ağırlığını torch ile yükle")
    a = ap.parse_args()

    run_dir = os.path.join(a.output_dir, "runs", a.exp)
    rows = []
    for fp in sorted(glob.glob(os.path.join(run_dir, "*", "fold*", "summary.json"))):
        with open(fp, encoding="utf-8") as f:
            s = json.load(f)
        ckpt = os.path.join(os.path.dirname(fp), "best_model.pth")
        rows.append({
            "model": s["model"],
            "fold": s["fold"],
            "best_epoch": s.get("best_epoch"),
            "test_F1": s.get("test_macro_f1_tta", s.get("test_macro_f1")),
            "test_acc": s.get("test_acc_tta"),
            "params_M": s.get("params_m"),
            "ms/img": s.get("ms_per_img"),
            "MB": os.path.getsize(ckpt) / 2**20 if os.path.exists(ckpt) else None,
        })
    if not rows:
        raise SystemExit(f"{run_dir} altında eğitilmiş model bulunamadı.")

    df = pd.DataFrame(rows)
    ozet = (df.groupby("model")
              .agg(fold=("fold", "count"), test_F1_ort=("test_F1", "mean"), test_F1_std=("test_F1", "std"),
                   test_acc_ort=("test_acc", "mean"), params_M=("params_M", "first"),
                   ms_img=("ms/img", "mean"), MB=("MB", "first"))
              .sort_values("test_F1_ort", ascending=False))
    pd.set_option("display.width", 140)
    print(f"\nDeney: {a.exp}  ({os.path.abspath(run_dir)})")
    print(f"Her model için 5-fold hasta bazlı çapraz doğrulama; F1 = Macro-F1 (TTA ile)\n")
    print(ozet.round(3).to_string())

    if a.yukle:
        import torch
        print("\nAğırlık dosyaları yükleniyor (fold0):")
        for m in ozet.index:
            sd = torch.load(os.path.join(run_dir, m, "fold0", "best_model.pth"), map_location="cpu")
            n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
            print(f"  {m:16s} {len(sd):4d} tensör, {n / 1e6:6.1f} M parametre  -> OK")


if __name__ == "__main__":
    main()
