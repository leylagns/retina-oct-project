# OCT Retina Sınıflandırma (OCTDL, 7 sınıf) + Çoklu Model Kıyası + XAI

OCTDL veri setindeki OCT B-scan görüntülerini 7 sınıfa ayırır (AMD, DME, ERM, Normal, RAO, RVO, VID),
9 farklı modeli hasta bazlı 5-fold çapraz doğrulamayla karşılaştırır ve her modelin **hangi hastalığı
yakalayıp yakalayamadığını** ve **nereye bakarak karar verdiğini** görselleştirir.

## Sonuçlar (hasta bazlı 5-fold, `abl_sampler`)
| Model | Macro-F1 | ROC-AUC |
|---|---|---|
| **Ensemble (ViT-S + Swin-T + ConvNeXt-T)** | **0.880 ± 0.011** | **0.993 ± 0.002** |
| ViT-Small | 0.865 ± 0.020 | 0.989 ± 0.004 |
| Swin-Tiny | 0.864 ± 0.017 | 0.990 ± 0.001 |
| ConvNeXt-Tiny | 0.863 ± 0.008 | 0.989 ± 0.004 |
| DenseNet121 | 0.853 ± 0.051 | 0.989 ± 0.002 |
| EfficientNet-B3 | 0.829 ± 0.044 | 0.981 ± 0.008 |
| MobileNetV3 | 0.818 ± 0.061 | 0.984 ± 0.004 |
| ResNet50 | 0.813 ± 0.039 | 0.985 ± 0.005 |
| EfficientNet-B0 | 0.796 ± 0.064 | 0.982 ± 0.007 |

Ensemble üyeleri aynı sonuçlara göre seçildiği için ensemble skoru hafif iyimser olabilir.
Tüm tablolar ve grafikler: [outputs/metrics/abl_sampler/report.md](outputs/metrics/abl_sampler/report.md)

> **Depoda olmayanlar:** OCTDL görüntüleri ve eğitilmiş modeller (`.pth`) boyutları nedeniyle eklenmedi.
> `python download_data.py` veri setini indirir, `python run_all.py --eda` modelleri eğitir (RTX 4060 Laptop'ta yaklaşık 4,5 saat).
> Arayüz eğitilmiş modellere ihtiyaç duyar; eğitimden sonra `python app.py --exp abl_sampler` ile açılır.

## Hızlı başlangıç: bilgisayarda (Windows + NVIDIA GPU)
Adım adım kurulum için **[LOCAL_SETUP.md](LOCAL_SETUP.md)** dosyasına bak. Kısaca:
```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python download_data.py
python run_all.py --quick --eda     # ~10-15 dk deneme
python run_all.py --eda             # tam deney
```
6 GB VRAM'de batch boyutu otomatik olarak 16'ya düşer ve gradient accumulation devreye girer.

## Hızlı başlangıç (Google Colab)
1. Bu klasörü Google Drive'a `MyDrive/retina_oct_project` olarak yükleyin.
2. `notebooks/OCTDL_Colab.ipynb` dosyasını Colab'da açın, çalışma zamanını **T4 GPU** yapın.
3. Hücreleri sırayla çalıştırın. Veri seti Mendeley Data'dan otomatik indirilir; olmazsa not defterindeki manuel yükleme hücresini kullanın.
4. Önce denemek için `QUICK_TEST = True` (birkaç dakika). Tam deney T4'te ~3-4 saat sürer; oturum koparsa aynı hücreyi yeniden çalıştırın, biten fold'lar atlanır.

## Tasarım kararları
| Konu | Karar | Neden |
|---|---|---|
| Bölme | Hasta bazlı `StratifiedGroupKFold`, 5 fold; her fold içinde hasta bazlı doğrulama | Veri sızıntısı yok; RAO (~22 görüntü) için tek test setinde 3-4 örnek kalırdı |
| Raporlama | Fold ort ± std + tüm görüntüler üzerinde out-of-fold metrikler | Az örnekli sınıflarda bile güvenilir tahmin |
| Dengesizlik | Weighted CE vs Focal vs WeightedRandomSampler (ResNet50 ile deney) | En iyisi tüm modellerde kullanılır |
| Ön işleme | Gri → 3 kanal, CLAHE, ImageNet normalizasyonu | OCT kontrastını iyileştirir |
| Augmentasyon | Yatay çevirme, ±10° döndürme, hafif ölçek/kaydırma, parlaklık/kontrast, speckle gürültü | Dikey çevirme yok (katman yönü bozulur) |
| Eğitim | AdamW (lr 1e-4, wd 1e-2), warmup + cosine, AMP, early stopping (val Macro-F1, patience 8) | Seçim kriteri ana metrikle aynı |
| Çıkarım | Yatay çevirme TTA + en iyi 3 modelin ensemble'ı | Ucuz kazanç |

## Modeller (`src/config.py` → `MODEL_ZOO`)
ResNet50, DenseNet121, MobileNetV3, EfficientNet-B0, EfficientNet-B3 (288²), ConvNeXt-Tiny, Swin-Tiny, ViT-Small
ve isteğe bağlı **RETFound** (OCT ön-eğitimli ViT-L; Hugging Face erişimi + `HF_TOKEN` gerekir).
Yeni model eklemek için `MODEL_ZOO`'ya bir satır eklemeniz yeterli.

## Klasör yapısı
```
retina_oct_project/
├── notebooks/OCTDL_Colab.ipynb   # uçtan uca Colab akışı (EDA dahil)
├── src/
│   ├── config.py        # ayarlar + model havuzu
│   ├── download.py      # OCTDL indirme / zip açma
│   ├── eda.py           # veri seti keşfi grafikleri
│   ├── dataset.py       # metadata, hasta bazlı fold, CLAHE, önbellek, Dataset, augmentasyon
│   ├── model.py         # timm modelleri, Focal Loss, Grad-CAM hedef katmanları
│   ├── train.py         # 5-fold eğitim, early stopping, TTA, devam etme
│   ├── evaluate.py      # kıyas tablosu ve tüm metrik grafikleri
│   └── xai_analysis.py  # Grad-CAM/++/Score-CAM/IG, odak skoru, hata analizi
├── run_all.py           # tek komutla tüm akış (--quick ile hızlı deneme)
├── download_data.py     # veri setini data/ altına indirir
├── LOCAL_SETUP.md       # Windows + VS Code kurulum rehberi
├── app.py               # Gradio arayüzü (tahmin, ısı haritası, sadakat testi, PDF rapor)
├── model_bilgi.py       # eğitilmiş modellerin özet tablosu
├── rapor/               # proje raporu
├── requirements.txt
└── outputs/
    ├── splits.csv                      # tüm modellerin kullandığı ortak bölme
    ├── runs/<deney>/<model>/fold<k>/   # best_model.pth, history.csv, test_preds.npz
    ├── metrics/<deney>/                # tablolar, grafikler, report.md
    └── gradcam_results/<deney>/        # ısı haritaları ve hata analizi
```

## Üretilen çıktılar
**Model kıyası** (`outputs/metrics/<deney>/`): `model_comparison.csv`, Macro-F1/AUC ort±std grafiği,
**sınıf bazlı recall ısı haritası** (hangi model hangi hastalığı yakalıyor), sınıf bazlı F1, normalize karmaşıklık
matrisleri, sınıf bazlı ROC eğrileri, kalibrasyon (ECE + reliability diagram), hız/boyut/başarı grafiği,
t-SNE ve UMAP gömme uzayları, eğitim eğrileri, McNemar testi, `report.md`.

**XAI** (`outputs/gradcam_results/<deney>/`): her model için sınıf galerisi (doğru + kaçırılan örnek),
Normal vs hastalık karşılaştırması, Grad-CAM / Grad-CAM++ / Score-CAM / Integrated Gradients karşılaştırması,
aynı görüntüde tüm modellerin tahmini ve odağı (kolay + zor örnekler), odak skoru tablosu
(ısı haritasının retina dokusu üzerinde kalan oranı), tüm modellerin yanıldığı görüntüler.

**Hata analizi**: her model için `errors.csv` (güven, doğru sınıf olasılığı, keskinlik, gürültü, odak skoru,
hata tipi), tek tek hata kartları ve özet grafik (güven dağılımı, kalite metrikleri, en sık karışan sınıf çiftleri).

## Komut satırı
```bash
python -m src.train --data_root data/OCTDL --models resnet50 convnext_tiny --exp main --loss wce
python -m src.evaluate --exp main
python app.py --exp abl_sampler
python model_bilgi.py
```

## Veri seti
Kulyabin M. et al. *OCTDL: Optical Coherence Tomography Dataset for Image-Based Deep Learning Methods.*
Scientific Data 11, 365 (2024). https://doi.org/10.1038/s41597-024-03182-7 — veri: https://data.mendeley.com/datasets/sncdhf53xc

> Araştırma/eğitim amaçlıdır; klinik tanı aracı değildir.
