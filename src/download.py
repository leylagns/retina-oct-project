"""OCTDL veri setini indirme (Mendeley Data) ve klasör kökünü bulma.

Öncelik sırası:
  1) Zaten açılmış bir klasör varsa onu kullan
  2) Google Drive'da bir zip varsa (ör. /content/drive/MyDrive/OCTDL.zip) onu aç
  3) Mendeley Data public API'den otomatik indir (DOI: 10.17632/sncdhf53xc)
Hiçbiri olmazsa manuel yükleme talimatı yazdırır.
"""
from __future__ import annotations

import glob
import os
import zipfile
from typing import Optional

MENDELEY_ID = "sncdhf53xc"
MENDELEY_PAGE = f"https://data.mendeley.com/datasets/{MENDELEY_ID}"
CLASS_DIRS = {"AMD", "DME", "ERM", "NO", "RAO", "RVO", "VID"}


def find_dataset_root(base: str) -> Optional[str]:
    """İçinde AMD/, NO/ ... klasörleri olan dizini bulur."""
    for d, subdirs, _ in os.walk(base):
        if "__MACOSX" in d:
            continue
        if len(CLASS_DIRS & {s.upper() for s in subdirs}) >= 5:
            return d
    return None


def _unzip_all(path: str, dest: str) -> None:
    print(f"[zip] açılıyor: {path}")
    with zipfile.ZipFile(path) as z:
        z.extractall(dest)
    # iç içe zip'ler
    for inner in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True):
        if inner != path:
            with zipfile.ZipFile(inner) as z:
                z.extractall(os.path.dirname(inner))
            os.remove(inner)


def _download(url: str, fp: str) -> None:
    import requests
    from tqdm.auto import tqdm
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(fp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=os.path.basename(fp)) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk); bar.update(len(chunk))


def download_from_mendeley(dest: str, versions=(4, 3, 2, 1)) -> bool:
    import requests
    os.makedirs(dest, exist_ok=True)
    for v in versions:
        try:
            api = f"https://data.mendeley.com/public-api/datasets/{MENDELEY_ID}/files?folder_id=root&version={v}"
            r = requests.get(api, timeout=30, headers={"Accept": "application/json"})
            if r.status_code != 200:
                continue
            files = r.json()
            if isinstance(files, dict):
                files = files.get("files", files.get("data", []))
            if not files:
                continue
            for f in files:
                name = f.get("filename") or f.get("name")
                url = (f.get("content_details") or {}).get("download_url") or f.get("download_url")
                if not (name and url):
                    continue
                fp = os.path.join(dest, name)
                if not os.path.exists(fp):
                    _download(url, fp)
                if fp.lower().endswith(".zip"):
                    _unzip_all(fp, dest)
                    os.remove(fp)
            print(f"[ok] Mendeley sürüm {v} indirildi.")
            return True
        except Exception as e:
            print(f"[uyarı] Mendeley v{v}: {type(e).__name__}: {e}")
    return False


def _place_labels(dest: str, root: Optional[str]) -> None:
    """Mendeley'de labels.csv zip'in dışında gelir: görüntü klasörünün içine kopyala."""
    if root is None or glob.glob(os.path.join(root, "*label*.csv")):
        return
    import shutil
    for c in glob.glob(os.path.join(dest, "**", "*label*.csv"), recursive=True):
        shutil.copy(c, root)
        print(f"[ok] {os.path.basename(c)} -> {root}")
        return


def get_octdl(dest: str = "/content/data", drive_zip: Optional[str] = None) -> str:
    """Veri setinin kök klasörünü döndürür (gerekirse indirir)."""
    root = find_dataset_root(dest) if os.path.isdir(dest) else None
    if root:
        _place_labels(dest, root)
        print(f"[ok] Veri hazır: {root}")
        return root
    os.makedirs(dest, exist_ok=True)
    local_zips = [z for z in glob.glob(os.path.join(dest, "*.zip"))]
    if not drive_zip and local_zips:      # elle indirilip data/ klasörüne konmuş zip
        drive_zip = local_zips[0]
    if drive_zip and os.path.exists(drive_zip):
        _unzip_all(drive_zip, dest)
    else:
        print("[indir] Mendeley Data'dan indiriliyor (~1-2 GB, birkaç dakika sürebilir)...")
        download_from_mendeley(dest)
    root = find_dataset_root(dest)
    _place_labels(dest, root)
    if root is None:
        raise RuntimeError(
            "Otomatik indirme başarısız oldu. Manuel yol:\n"
            f"  1) {MENDELEY_PAGE} adresinden 'Download All' ile zip'i indirin\n"
            f"  2) Bilgisayarda: zip'i '{os.path.abspath(dest)}' klasörüne koyun (açmanıza gerek yok) ve komutu tekrar çalıştırın\n"
            "     Colab'da: zip'i Drive'a yükleyip DRIVE_ZIP yolunu girin ya da yükleme hücresini kullanın")
    print(f"[ok] Veri hazır: {root}")
    return root
