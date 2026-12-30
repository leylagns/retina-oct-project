"""OCTDL veri setini data/ klasörüne indirir.

    python download_data.py

Otomatik indirme olmazsa: https://data.mendeley.com/datasets/sncdhf53xc adresinden
'Download All' ile zip'i indirip proje içindeki data/ klasörüne koyun ve bu komutu tekrar çalıştırın.
"""
import sys

from src.download import get_octdl

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    try:
        root = get_octdl(sys.argv[1] if len(sys.argv) > 1 else "data")
    except RuntimeError as e:
        print(e); sys.exit(1)
    from src.dataset import build_metadata
    df = build_metadata(root)
    print(f"\n{len(df)} görüntü, {df['patient_id'].nunique()} hasta")
    print(df["label"].value_counts().to_string())
