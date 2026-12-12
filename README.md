# Perakende Sepet ve Müşteri Segmentasyonu — Gaussian Mixture Model

**Ders:** Veri Madenciliği (2026–2027 Güz) · **Problem türü:** Kümeleme (Clustering) · **Algoritma:** Gaussian Mixture Model (GMM)

**Veri seti:** *Retail Store Sales: Dirty for Data Cleaning* — Kaggle
<https://www.kaggle.com/datasets/ahmedmohamed2003/retail-store-sales-dirty-for-data-cleaning>
12.575 işlem × 11 özellik; 8 kategori, 200 ürün, 25 müşteri, 2022-01-01 → 2025-01-18.

---

## 1. Kurulum ve çalıştırma

```bash
pip install -r requirements.txt
python main.py                      # tüm modüller (~5 dk)
python main.py --quick              # özellik seçimi deneyi atlanır (~1.5 dk)
python main.py --stage experiments  # tek bir modül
```

Stage adları: `stats, viz, advviz, similarity, quality, clean, transform, reduction, experiments, report, presentation`

Her modül:
- grafiklerini `outputs/figures/<modül>/` klasörüne,
- tablolarını `outputs/tables/<modül>/` klasörüne (CSV + Markdown),
- yorumlu bulgu raporunu `outputs/reports/<modül>.md` dosyasına yazar.

**Genel sonuç özeti:** `outputs/reports/00_SONUC_OZETI.md`

**Sunum (45 slayt):** `outputs/sunum/Perakende_Sepet_Segmentasyonu_GMM.pptx` — `python main.py --stage presentation` ile tablolardan yeniden üretilir.

**İngilizce sunum (45 slayt):** `outputs/sunum/Retail_Basket_Segmentation_GMM_EN.pptx`: Türkçe sunumun birebir çevirisi (metin, tablo, grafik yazıları). `python main.py --stage presentation_en` ile üretilir (~5 dk; tam hatta dahil değildir). Çeviri sözlükleri `src/i18n/`, İngilizce grafikler `outputs/figures_en/` altındadır. Türkçe çıktılara dokunmaz.

## 2. Yol haritası ve duyuru maddeleriyle eşleşme

| # | Modül (`src/`) | Duyuru maddesi | İçerik |
|---|---|---|---|
| 1 | `statistics_analysis.py` | 5.1 | Özellik türleri, ortalama / ağırlıklı / kırpılmış ortalama, medyan, mod, varyans, std, MAD, çeyreklikler, IQR, beş sayı özeti, çarpıklık, basıklık, 4 normallik testi, kovaryans ve korelasyon matrisleri (Pearson/Spearman), ki-kare, Cramér's V, MCAR testi (Bonferroni), Kruskal-Wallis |
| 2 | `visualization.py` | 5.2 (temel) | Histogram, boxplot, quantile plot, Q-Q (normal + iki örneklem), scatter, scatter matrix, bar, heatmap, eksik değer matrisi ve desenleri |
| 3 | `advanced_visualization.py` | 5.2 (ileri) | Pixel-oriented, circle segments, geometric projection (PCA), parallel coordinates, landscapes, Chernoff faces, stick figures, star glyphs, squarified tree-map, sunburst, dimensional stacking, worlds-within-worlds, tag cloud, sosyal ağ. **Hepsi elle yazılmıştır, ek paket gerekmez.** |
| 4 | `similarity.py` | 5.3 | Veri / benzerlik / uzaklık matrisleri; Öklid, Manhattan, Minkowski, Supremum, Hamming, Jaccard, kosinüs, simetrik / asimetrik ikili, basit eşleştirme, sıralı, Gower. Ölçülerin karşılaştırması (Spearman + k-NN örtüşmesi), ölçeklemenin uzaklığa etkisi |
| 5 | `data_quality.py` | 3.1, Deney I-5 | Problem envanteri: eksik, tutarsız, hatalı, tekrar, aykırı değer (IQR, Z, Modified-Z, DBSCAN, K-Means, LOF), gereksiz ve fazlalık özellikler |
| 6 | `cleaning.py` | 5.4, 5.5 | Denetim günlüklü temizlik hattı, deterministik geri kazanım, ürün kataloğu + takvim ile yıldız şema (veri bütünleştirme), bin ve regresyon ile düzleştirme |
| 7 | `transformation.py` | 5.6, 5.7 | Min-Max, Z-Score, Decimal, MAD (formül + doğrulama), log dönüşümü, encoding, özellik üretme, aggregation, eşit genişlik / eşit frekans / histogram / k-means / karar ağacı / **ChiMerge** ayrıklaştırma, kavram hiyerarşileri |
| 8 | `reduction.py` | 5.8, 5.9 | SRSWOR, SRSWR, tabakalı ve küme örnekleme, veri küpü roll-up / drill-down, histogram, kümeleme tabanlı indirgeme, regresyon, **log-lineer model**, **Haar DWT (elle)**, kayıpsız sıkıştırma, PCA |
| 9 | `experiments.py` | 6, 7.2, 9, 10 | K seçimi, kovaryans tipi, **Deney I vs Deney II**, kümülatif ablasyon, normalizasyon / doldurma / dönüşüm / binning / özellik seçimi / PCA / örnekleme karşılaştırmaları, stabilite, müşteri segmentasyonu |
| 10 | `report.py` | 8 | Veri kalitesi önce/sonra tablosu ve genel özet |
| 11 | `presentation.py` | 11 | Ödevin 17 başlığını kapsayan PPTX sunum (sayılar tablolardan okunur) |
| 11b | `presentation_en.py` | 11 | Aynı sunumun İngilizce kopyası (sözlük: `src/i18n/`) |
| – | `preprocessing.py` | 6.3 | Tüm ön işleme adımları **sklearn transformer** olarak yazılmıştır → `Pipeline` içinde yalnızca eğitimde öğrenilir (veri sızıntısı yok) |
| – | `modeling.py` | 6.3, 7.2 | Ortak deney protokolü, GMM pipeline'ları, değerlendirme ölçütleri |

## 3. Deney protokolü

- **Aynı gözlemler:** Sepet tutarı bilinen 11.971 işlem. Tutarı ve adedi birlikte eksik olan 604 kayıt iki deneyde de yoktur.
- **Aynı bölme:** %80 eğitim / %20 test, `random_state=42`, kategoriye göre tabakalı. Ön işleme ve GMM yalnızca eğitim setinde `fit` edilir, test setine `predict` ile uygulanır.
- **Aynı model parametreleri** (`config.GMM_PARAMS`): `n_components=4, covariance_type='full', n_init=5, reg_covar=0.01, init_params='kmeans', random_state=42`
- **Deney I (minimum düzenleme):** `transaction_id` çıkarılır, metin kolonlar tam sayı koduna, tarih gün sayısına çevrilir, eksikler −1 ile doldurulur.
- **Deney II:** deterministik fiyat onarımı (price = total / quantity) → katalogdan ürün → indirim 'Unknown' → özellik üretme → özellik seçimi (price, quantity, total) → Z-Score → GMM.
- **Karşılaştırılabilir değerlendirme:** İki deneyin özellik uzayları farklı olduğu için silhouette ve benzeri ölçütler ayrıca **ortak bir referans uzayda** (z-skor birim fiyat, adet, tutar) hesaplanır. Ek olarak η² (tutar varyansının açıklanan oranı), bağlam NMI (segmentler alakasız bir özelliği mi yakalıyor?) ve bootstrap ARI (stabilite) raporlanır.
- **Ek deneylerdeki seçimler** eğitimden ayrılan doğrulama kümesiyle yapılır; test seti yalnızca raporlama içindir.

## 4. Temel sonuçlar (test verisi)

| Ölçüt | Deney I (öncesi) | Deney II (sonrası) |
|---|---|---|
| Silhouette (referans uzay) ↑ | 0.083 | **0.403** |
| Davies-Bouldin (referans uzay) ↓ | 3.086 | **0.772** |
| Calinski-Harabasz (referans uzay) ↑ | 356 | **2360** |
| η² sepet tutarı ↑ | 0.266 | **0.773** |
| Maks. bağlam NMI ↓ | 0.348 (eksik fiyat!) | **0.007** |
| Özellik sayısı | 10 | 3 |

Kesin değerler `outputs/tables/09_experiments/exp1_vs_exp2.md` dosyasındadır; süreler makineye göre değişir.

**Bulunan sepet segmentleri:** Ucuz ürün – az adet · Ucuz ürün – çok adet · Pahalı ürün – az adet · Pahalı ürün – çok adet. Sonuncusu sepetlerin ~%25'i, cironun ~%50'sidir.

## 5. Üretilen dosyalar

Depoda yalnızca kod ve orijinal veri bulunur. Aşağıdaki dosyalar `python main.py` çalıştırılınca oluşur:

| Dosya | İçerik |
|---|---|
| `data/raw/retail_store_sales.csv` | Orijinal veri seti |
| `data/processed/retail_store_sales_clean.csv` | Temizlenmiş, bütünleştirilmiş veri seti (11.971 × 24) |
| `data/processed/dim_product_catalog.csv`, `dim_calendar.csv` | Bütünleştirme boyut tabloları |
| `data/processed/model_train_processed.csv`, `model_test_processed.csv` | Deney II modeline giren matrisler + segment ve segment olasılığı |
| `data/processed/train_test_split_ids.csv` | Eğitim/test bölmesi (tekrarlanabilirlik) |
| `outputs/` | Tüm grafikler, tablolar, raporlar ve sunumlar |

## 6. Veri seti hakkında not

Veri seti sentetiktir. Fiyat, adet, müşteri, ödeme yöntemi, lokasyon ve tarih birbirinden bağımsız ve düzgün dağılımlıdır. Bu nedenle sepet segmentlerini belirleyen tek gerçek yapı `total = price × quantity` ilişkisidir. Müşteri düzeyinde istatistiksel olarak güçlü bir ayrışma yoktur. Bu durum raporlarda açıkça belirtilmiş ve yorumlanmıştır. Veriye yapay hata eklenmemiştir.
