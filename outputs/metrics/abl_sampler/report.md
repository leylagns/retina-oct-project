# OCTDL model karşılaştırması — deney `abl_sampler`

Hasta bazlı 5-fold çapraz doğrulama; her görüntü tam olarak bir kez test edildi (out-of-fold). TTA=açık, kayıp=ce, sampler=True.

| Model | Macro-F1 | Balanced Acc | ROC-AUC | ECE | Param (M) | ms/görüntü |
|---|---|---|---|---|---|---|
| ensemble_top3 | 0.880 ± 0.011 | 0.875 ± 0.016 | 0.993 ± 0.002 | 0.024 | 77.0 | 20.9 |
| vit_small | 0.865 ± 0.020 | 0.863 ± 0.031 | 0.989 ± 0.004 | 0.043 | 21.7 | 6.2 |
| swin_tiny | 0.864 ± 0.017 | 0.862 ± 0.023 | 0.990 ± 0.001 | 0.043 | 27.5 | 10.3 |
| convnext_tiny | 0.863 ± 0.008 | 0.853 ± 0.013 | 0.989 ± 0.004 | 0.049 | 27.8 | 4.4 |
| densenet121 | 0.853 ± 0.051 | 0.843 ± 0.048 | 0.989 ± 0.002 | 0.041 | 7.0 | 19.1 |
| efficientnet_b3 | 0.829 ± 0.044 | 0.822 ± 0.055 | 0.981 ± 0.008 | 0.056 | 10.7 | 12.4 |
| mobilenetv3 | 0.818 ± 0.061 | 0.819 ± 0.052 | 0.984 ± 0.004 | 0.056 | 4.2 | 4.6 |
| resnet50 | 0.813 ± 0.039 | 0.814 ± 0.039 | 0.985 ± 0.005 | 0.022 | 23.5 | 5.6 |
| efficientnet_b0 | 0.796 ± 0.064 | 0.792 ± 0.064 | 0.982 ± 0.007 | 0.057 | 4.0 | 6.6 |

## Sınıf bazlı recall (hastalığı yakalama oranı)

| Model | AMD | DME | ERM | Normal | RAO | RVO | VID |
|---|---|---|---|---|---|---|---|
| ensemble_top3 | 0.96 | 0.85 | 0.91 | 0.97 | 0.86 | 0.70 | 0.88 |
| vit_small | 0.96 | 0.85 | 0.89 | 0.95 | 0.86 | 0.68 | 0.86 |
| swin_tiny | 0.96 | 0.84 | 0.88 | 0.95 | 0.86 | 0.74 | 0.82 |
| convnext_tiny | 0.96 | 0.86 | 0.92 | 0.95 | 0.77 | 0.68 | 0.83 |
| densenet121 | 0.97 | 0.81 | 0.86 | 0.98 | 0.73 | 0.71 | 0.84 |
| efficientnet_b3 | 0.96 | 0.76 | 0.90 | 0.94 | 0.77 | 0.62 | 0.78 |
| mobilenetv3 | 0.97 | 0.82 | 0.83 | 0.93 | 0.77 | 0.57 | 0.87 |
| resnet50 | 0.95 | 0.84 | 0.86 | 0.96 | 0.64 | 0.64 | 0.84 |
| efficientnet_b0 | 0.95 | 0.76 | 0.81 | 0.94 | 0.73 | 0.57 | 0.79 |

Ensemble üyeleri: vit_small, swin_tiny, convnext_tiny. Not: üyeler aynı OOF sonuçlarına göre seçildiği için ensemble skoru hafif iyimser olabilir.

## Grafikler

![01_macro_f1_comparison.png](01_macro_f1_comparison.png)
![02_per_class_recall.png](02_per_class_recall.png)
![03_per_class_f1.png](03_per_class_f1.png)
![04_confusion_matrices.png](04_confusion_matrices.png)
![05_roc_convnext_tiny.png](05_roc_convnext_tiny.png)
![05_roc_densenet121.png](05_roc_densenet121.png)
![05_roc_efficientnet_b0.png](05_roc_efficientnet_b0.png)
![05_roc_efficientnet_b3.png](05_roc_efficientnet_b3.png)
![05_roc_ensemble_top3.png](05_roc_ensemble_top3.png)
![05_roc_mobilenetv3.png](05_roc_mobilenetv3.png)
![05_roc_resnet50.png](05_roc_resnet50.png)
![05_roc_swin_tiny.png](05_roc_swin_tiny.png)
![05_roc_vit_small.png](05_roc_vit_small.png)
![06_reliability.png](06_reliability.png)
![07_speed_vs_f1.png](07_speed_vs_f1.png)
![08_embeddings_tsne.png](08_embeddings_tsne.png)
![08_embeddings_umap.png](08_embeddings_umap.png)
![09_training_curves.png](09_training_curves.png)