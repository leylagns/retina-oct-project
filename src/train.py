"""Eğitim: hasta bazlı 5-fold çapraz doğrulama, Early Stopping (val Macro-F1),
AMP, TTA ve kaldığı yerden devam etme (Colab oturumu kopsa bile).

Kullanım (komut satırı):
    python -m src.train --data_root data/OCTDL --models resnet50 convnext_tiny --exp main --loss wce
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from .config import CLASSES, DEFAULT_MODELS, NUM_CLASSES, Config
from .dataset import (OCTDataset, build_metadata, check_no_leakage, compute_class_weights,
                      get_transforms, load_image_cache, make_splits, make_weighted_sampler)
from .model import build_criterion, build_model, count_params, measure_speed, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# Veri hazırlığı (bölmeler diske yazılır; tüm modeller AYNI bölmeleri kullanır)
# ---------------------------------------------------------------------------
def prepare_data(cfg: Config, verbose: bool = True) -> pd.DataFrame:
    os.makedirs(cfg.output_dir, exist_ok=True)
    fp = os.path.join(cfg.output_dir, "splits.csv")
    if os.path.exists(fp):
        df = pd.read_csv(fp, dtype={"patient_id": str})
        if os.path.exists(df["path"].iloc[0]):
            return df
        # Veri başka bir yere taşındıysa yolları yeniden eşle
        fresh = build_metadata(cfg.data_root, cfg.labels_csv).set_index("file")["path"]
        df["path"] = df["file"].map(fresh)
        df.to_csv(fp, index=False)
        return df
    df = build_metadata(cfg.data_root, cfg.labels_csv)
    df = make_splits(df, cfg.n_folds, cfg.inner_val_splits, cfg.seed)
    check_no_leakage(df, cfg.n_folds)
    df.to_csv(fp, index=False)
    if verbose:
        print(f"{len(df)} görüntü, {df['patient_id'].nunique()} hasta")
        print(df["label"].value_counts().reindex(CLASSES).to_string())
    return df


# ---------------------------------------------------------------------------
# Tahmin
# ---------------------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device: str, tta: bool = False, amp: bool = True) -> Dict[str, np.ndarray]:
    model.eval()
    out = {"idx": [], "y": [], "probs": [], "probs_tta": [], "feats": []}
    use_amp = amp and device.startswith("cuda")
    for x, y, idx in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            f = model.forward_features(x)
            logits = model.forward_head(f)
            emb = model.forward_head(f, pre_logits=True)
            p = F.softmax(logits.float(), 1)
            if tta:
                p2 = F.softmax(model(torch.flip(x, dims=[3])).float(), 1)
                out["probs_tta"].append(((p + p2) / 2).cpu())
        out["probs"].append(p.cpu()); out["feats"].append(emb.float().cpu())
        out["y"].append(y); out["idx"].append(idx)
    res = {k: torch.cat(v).numpy() for k, v in out.items() if v}
    if not tta:
        res["probs_tta"] = res["probs"]
    return res


def metrics_from_probs(y: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    pred = probs.argmax(1)
    eps = 1e-7
    return dict(
        macro_f1=f1_score(y, pred, average="macro", labels=range(NUM_CLASSES), zero_division=0),
        bal_acc=balanced_accuracy_score(y, pred),
        acc=float((pred == y).mean()),
        nll=float(-np.log(probs[np.arange(len(y)), y] + eps).mean()),
    )


def _lr_lambda(cfg: Config, steps_per_epoch: int, total_epochs: int):
    warm = cfg.warmup_epochs * steps_per_epoch
    total = total_epochs * steps_per_epoch

    def fn(step):
        if step < warm:
            return (step + 1) / max(1, warm)
        prog = (step - warm) / max(1, total - warm)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return fn


# ---------------------------------------------------------------------------
# Tek fold eğitimi
# ---------------------------------------------------------------------------
def train_one_fold(cfg: Config, model_key: str, fold: int, df: pd.DataFrame,
                   images: np.ndarray, device: Optional[str] = None, verbose: bool = True) -> dict:
    device = device or get_device()
    out_dir = os.path.join(cfg.runs_dir, model_key, f"fold{fold}")
    done_fp = os.path.join(out_dir, "summary.json")
    if os.path.exists(done_fp):
        if verbose:
            print(f"[atla] {model_key} fold{fold} zaten tamam.")
        with open(done_fp, encoding="utf-8") as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    set_seed(cfg.seed + fold)
    mcfg = cfg.model_cfg(model_key)

    split = df[f"split_{fold}"].values
    labels = df["label_idx"].values
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))

    eff_bs = mcfg["batch_size"]
    bs = min(eff_bs, cfg.max_batch_size) if cfg.max_batch_size else eff_bs
    if cfg.max_batch_size and "low_vram_batch" in mcfg:
        bs = min(bs, mcfg["low_vram_batch"])
    accum = max(1, math.ceil(eff_bs / bs))   # küçük VRAM: bs x accum = etkin batch
    ds_tr = OCTDataset(images, labels, tr, get_transforms(True, cfg.speckle_aug))
    ds_ev = lambda ix: OCTDataset(images, labels, ix, get_transforms(False))
    sampler = make_weighted_sampler(labels[tr]) if cfg.use_sampler else None
    pin = device.startswith("cuda")
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=sampler is None, sampler=sampler, drop_last=True,
                       num_workers=cfg.num_workers, pin_memory=pin, persistent_workers=cfg.num_workers > 0)
    dl_va = DataLoader(ds_ev(va), batch_size=bs * 2, num_workers=cfg.num_workers, pin_memory=pin)
    dl_te = DataLoader(ds_ev(te), batch_size=bs * 2, num_workers=cfg.num_workers, pin_memory=pin)

    model = build_model(model_key, cfg).to(device)
    class_w = compute_class_weights(labels[tr]).to(device)
    criterion = build_criterion(cfg, class_w).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=mcfg["lr"], weight_decay=cfg.weight_decay)
    n_batches = len(dl_tr) if cfg.max_train_batches is None else min(len(dl_tr), cfg.max_train_batches)
    steps = math.ceil(n_batches / accum)
    if cfg.scheduler == "cosine":
        sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg, steps, cfg.epochs))
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    use_amp = cfg.amp and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = dict(f1=-1.0, nll=1e9, epoch=-1)
    best_state, bad, history = None, 0, []
    if verbose and accum > 1:
        print(f"  {model_key}: batch {bs} x {accum} birikim = etkin batch {bs * accum}")
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        run_loss, n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for b, (x, y, _) in enumerate(dl_tr):
            if b >= n_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss / accum).backward()
            if (b + 1) % accum == 0 or b + 1 == n_batches:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                if cfg.scheduler == "cosine":
                    sched.step()
            run_loss += loss.item() * len(y); n += len(y)

        pv = predict(model, dl_va, device, tta=False, amp=cfg.amp)
        m = metrics_from_probs(pv["y"], pv["probs"])
        if cfg.scheduler != "cosine":
            sched.step(m["macro_f1"])
        history.append(dict(epoch=epoch, train_loss=run_loss / max(1, n), val_loss=m["nll"],
                            val_macro_f1=m["macro_f1"], val_bal_acc=m["bal_acc"], lr=opt.param_groups[0]["lr"]))
        improved = m["macro_f1"] > best["f1"] + 1e-4 or (abs(m["macro_f1"] - best["f1"]) <= 1e-4 and m["nll"] < best["nll"])
        if improved:
            best = dict(f1=m["macro_f1"], nll=m["nll"], epoch=epoch)
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
        if verbose:
            print(f"  {model_key} f{fold} ep{epoch:02d} loss={history[-1]['train_loss']:.3f} "
                  f"val_loss={m['nll']:.3f} val_F1={m['macro_f1']:.3f} {'*' if improved else ''}")
        if bad >= cfg.patience:
            if verbose:
                print(f"  Early stopping (en iyi epoch {best['epoch']})")
            break
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    if cfg.save_checkpoints:
        save_checkpoint(model, os.path.join(out_dir, "best_model.pth"))
    pt = predict(model, dl_te, device, tta=cfg.tta, amp=cfg.amp)
    np.savez_compressed(os.path.join(out_dir, "test_preds.npz"), **pt)
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    mt = metrics_from_probs(pt["y"], pt["probs"])
    mtt = metrics_from_probs(pt["y"], pt["probs_tta"])
    summary = dict(model=model_key, fold=fold, exp=cfg.exp_name, loss=cfg.loss, sampler=cfg.use_sampler,
                   best_epoch=best["epoch"], epochs_run=len(history), val_macro_f1=best["f1"],
                   test_macro_f1=mt["macro_f1"], test_macro_f1_tta=mtt["macro_f1"],
                   test_bal_acc_tta=mtt["bal_acc"], test_acc_tta=mtt["acc"],
                   n_train=len(tr), n_val=len(va), n_test=len(te), train_time_s=train_time,
                   params_m=count_params(model), img_size=mcfg["img_size"], batch_size=bs, accum_steps=accum)
    if fold == (cfg.folds_to_run or [0])[0]:
        summary["ms_per_img"] = measure_speed(model, mcfg["img_size"], device)
    with open(done_fp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if verbose:
        print(f"[{model_key} fold{fold}] test Macro-F1={mt['macro_f1']:.3f} (TTA {mtt['macro_f1']:.3f}), "
              f"süre {train_time/60:.1f} dk")
    del model, opt
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Çapraz doğrulama
# ---------------------------------------------------------------------------
def run_cv(cfg: Config, model_keys: List[str], device: Optional[str] = None) -> pd.DataFrame:
    device = device or get_device()
    df = prepare_data(cfg)
    cfg.save(os.path.join(cfg.runs_dir, "config.json"))
    folds = cfg.folds_to_run if cfg.folds_to_run is not None else list(range(cfg.n_folds))
    rows = []
    for mk in model_keys:
        try:
            images = load_image_cache(df, cfg, cfg.model_cfg(mk)["img_size"])
            for k in folds:
                rows.append(train_one_fold(cfg, mk, k, df, images, device))
        except Exception as e:  # bir model başarısız olursa (ör. RETFound erişimi yok) diğerlerine devam et
            print(f"[HATA] {mk}: {type(e).__name__}: {e}")
    res = pd.DataFrame(rows)
    if len(res):
        print(res.groupby("model")[["test_macro_f1", "test_macro_f1_tta"]].agg(["mean", "std"]).round(3))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/OCTDL")
    ap.add_argument("--output_dir", default="outputs")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--exp", default="main")
    ap.add_argument("--loss", default="wce", choices=["ce", "wce", "focal"])
    ap.add_argument("--sampler", action="store_true")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    cfg = Config(data_root=a.data_root, output_dir=a.output_dir, exp_name=a.exp, loss=a.loss,
                 use_sampler=a.sampler, epochs=a.epochs, patience=a.patience, folds_to_run=a.folds)
    run_cv(cfg, a.models)


if __name__ == "__main__":
    main()
