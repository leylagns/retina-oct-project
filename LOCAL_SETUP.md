# Bilgisayarda çalıştırma (Windows + VS Code + NVIDIA GPU)

Bu rehber MSI Cyborg 15 (RTX 4060 Laptop 8 GB / RTX 3060 Laptop 6 GB) için hazırlandı. Kod GPU belleğini
kendisi algılar: 6 GB'ta batch boyutunu 16'ya, 8 GB'ta 24'e düşürür. Daha büyük batch'ler gradient accumulation ile taklit edilir,
yani sonuçlar Colab'daki ile aynı ayarlarla elde edilir.

## 1. NVIDIA sürücüsünü kontrol et
PowerShell'i aç ve şunu yaz:
```powershell
nvidia-smi
```
Üstte ekran kartının adını (ör. `NVIDIA GeForce RTX 4060 Laptop GPU`) ve sağ üstte `CUDA Version: 12.x` görmelisin.
Komut bulunamazsa ya da sürüm 12'den küçükse GeForce Experience veya
https://www.nvidia.com/Download/index.aspx üzerinden güncel sürücüyü kur ve bilgisayarı yeniden başlat.

## 2. Python 3.11 kur
https://www.python.org/downloads/release/python-3119/ adresinden **Windows installer (64-bit)** indir.
Kurulumda **"Add python.exe to PATH"** kutusunu işaretle. Kontrol et:
```powershell
py -3.11 --version
```

## 3. Projeyi aç ve sanal ortam oluştur
Zip'i örneğin `C:\projeler\retina_oct_project` klasörüne aç. Yolda Türkçe karakter ve boşluk olmaması en sorunsuzudur.
```powershell
cd C:\projeler\retina_oct_project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
"running scripts is disabled" hatası alırsan bir kez şunu çalıştır, sonra tekrar etkinleştir:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Satırın başında `(.venv)` görünüyorsa sanal ortam etkin demektir.

## 4. CUDA destekli PyTorch ve diğer kütüphaneler
**Önce** PyTorch'u CUDA sürümüyle kur. Düz `pip install torch` CPU sürümünü kurar, o yüzden index adresi önemli:
```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```
GPU'yu görüyor mu kontrol et:
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
`True` ve ekran kartının adı yazmalı. `False` yazarsa PyTorch CPU sürümü kurulmuş demektir:
`pip uninstall -y torch torchvision` yapıp yukarıdaki `--index-url` satırını tekrar çalıştır.
(Güncel komut için https://pytorch.org/get-started/locally/ sayfasında Windows / Pip / CUDA seçebilirsin.)

## 5. Veri setini indir
```powershell
python download_data.py
```
OCTDL, `data\` klasörüne iner (~1-2 GB). Otomatik indirme olmazsa:
1. https://data.mendeley.com/datasets/sncdhf53xc adresinde **Download All** ile zip'i indir.
2. Zip'i proje içindeki `data\` klasörüne koy. Açmana gerek yok.
3. `python download_data.py` komutunu tekrar çalıştır.

## 6. Çalıştır
**Önce hızlı deneme (~10-15 dk):** her adımın çalıştığını görmek için
```powershell
python run_all.py --quick --eda
```
Çıktılar `outputs_quick\` altına yazılır.

**Tam deney (~3-5 saat):** kayıp fonksiyonu deneyi + 8 model x 5 fold + değerlendirme + Grad-CAM + hata analizi
```powershell
python run_all.py --eda
```
- Yarıda kesilirse aynı komutu tekrar çalıştır: biten fold'lar atlanır.
- Laptop'u **prize tak** ve Windows'ta uykuyu kapat (Ayarlar → Sistem → Güç → Ekran ve uyku → "Hiçbir zaman").
- Yalnızca bazı modeller: `python run_all.py --models resnet50 convnext_tiny swin_tiny`
- Bellek hatası (`CUDA out of memory`) alırsan: `python run_all.py --max_batch 8`

**Sonuçlar:**
- `outputs\metrics\<deney>\report.md`: özet tablo ve tüm grafikler
- `outputs\metrics\<deney>\02_per_class_recall.png`: hangi model hangi hastalığı yakalıyor
- `outputs\gradcam_results\<deney>\`: ısı haritaları, modeller arası karşılaştırma, hata analizi
- `outputs\eda\`: veri seti keşif grafikleri

**Arayüz:** `python app.py --exp main`, sonra tarayıcıda http://127.0.0.1:7860 adresini aç.
(Kayıp deneyinde Focal ya da Sampler kazanırsa deney adı `abl_focal` / `abl_sampler` olur. `run_all.py` en sonda doğru komutu yazdırır.)

## 7. VS Code'da not defteriyle çalışmak (isteğe bağlı)
1. VS Code'a **Python** ve **Jupyter** eklentilerini kur.
2. `File → Open Folder` ile `retina_oct_project` klasörünü aç.
3. `notebooks\OCTDL_Colab.ipynb` dosyasını aç. Sağ üstteki **Select Kernel** menüsünden `.venv (Python 3.11)` seç.
4. Hücreleri sırayla çalıştır. Not defteri Colab'da olmadığını kendisi algılar: Drive bağlamaz, veriyi `data\`, sonuçları `outputs\` altına yazar. Veri seti keşfi (EDA) grafiklerini burada görebilirsin.

Uzun eğitimi not defteri yerine terminalde (`python run_all.py`) çalıştırmak daha güvenlidir. Not defteri penceresi kapanırsa eğitim de durur, terminal ise arka planda devam eder. Eğitim bitince grafikleri not defterinde inceleyebilirsin.

## Sık karşılaşılan sorunlar
| Sorun | Çözüm |
|---|---|
| `torch.cuda.is_available()` → False | PyTorch'u `--index-url .../cu128` ile yeniden kur (adım 4) |
| `CUDA out of memory` | `--max_batch 8`; açık olan oyun ve tarayıcı gibi GPU kullanan programları kapat |
| `UnicodeEncodeError` | Terminalde önce `$env:PYTHONUTF8=1` yaz |
| DataLoader takılıyor / hata | Windows'ta varsayılan `num_workers=0` zaten güvenli; `--workers 0` ile zorla |
| Çok yavaş (her epoch dakikalar) | `nvidia-smi` ile GPU kullanımına bak; laptop'u prize tak, Windows güç modunu "En iyi performans" yap |
