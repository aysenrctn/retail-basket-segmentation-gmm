"""
report.py  (Modül 10 - Sonuçların derlenmesi)
=============================================
* Duyuru Madde 8 formatında "Veri kalitesinin karşılaştırılması" tablosu
  (Deney I modeline giren veri vs Deney II modeline giren veri, eğitim seti)
* Deney I / Deney II karşılaştırma tablosu (Madde 7.2 formatı)
* Tüm modüllerin raporlarına bağlantı veren genel özet: outputs/reports/00_SONUC_OZETI.md
"""
import numpy as np
import pandas as pd

from . import config as C
from .modeling import build_exp1, build_exp2, get_split
from .utils import Report, banner, save_table

SECTION = "10_summary"


def iqr_outliers(M):
    M = np.asarray(M, float)
    q1, q3 = np.percentile(M, [25, 75], axis=0)
    iqr = q3 - q1
    return int(((M < q1 - 1.5 * iqr) | (M > q3 + 1.5 * iqr)).any(axis=1).sum())


def data_quality_table():
    train, _ = get_split()
    X1 = build_exp1()[:-1].fit(train).transform(train)
    raw_view = train.drop(columns=[C.ID_COL])
    pre2 = build_exp2()[:-1].fit(train)
    X2 = pd.DataFrame(pre2.transform(train), columns=["price_z", "quantity_z", "total_z"])
    num_raw = train[["price", "quantity", C.AMOUNT]]
    t = pd.DataFrame({
        "Ön işleme öncesi (Deney I girdisi)": [
            len(train), X1.shape[1], int(raw_view.isna().sum().sum()),
            int(raw_view.duplicated().sum()),
            int(((X1 == -1).sum().sum())),
            iqr_outliers(num_raw.dropna()),
            round(train.memory_usage(deep=True).sum() / 1024 ** 2, 3),
        ],
        "Ön işleme sonrası (Deney II girdisi)": [
            len(X2), X2.shape[1], int(X2.isna().sum().sum()),
            int(train.drop(columns=[C.ID_COL]).duplicated().sum()),
            0,
            iqr_outliers(X2),
            round(X2.memory_usage(deep=True).sum() / 1024 ** 2, 3),
        ],
    }, index=["Eğitim kaydı sayısı", "Özellik sayısı", "Eksik değer (hücre)", "Tekrarlanan kayıt",
              "Yapay sentinel (-1) değer", "IQR aykırı değer (satır)", "Veri boyutu (MB)"])
    t["değişikliğin nedeni"] = [
        "Gözlem kaybı yok: segmentasyon aynı 9.576 sepet üzerinde",
        "Gereksiz (bağlam, tarih, kimlik) ve fazlalık (item, kategori) özellikler çıkarıldı",
        "price: deterministik onarım, item: katalog, discount: 'Unknown' (sonra çıkarıldı)",
        "Tekrar yok (kimlik+tarih hariç benzer kayıtlar gerçek tekrar alışveriştir)",
        "Deney I'de eksikler -1 ile kodlanmıştı; Deney II'de gerçek değerle onarıldı",
        "Aykırılar gerçek değerdir (yüksek fiyat × yüksek adet), silinmedi; artışın nedeni fiyatı onarılan satırların da hesaba katılmasıdır",
        "Daha az kolon + sayısal matris",
    ]
    return t


def run():
    banner("MODÜL 10 - SONUÇ ÖZETİ")
    dq = data_quality_table()
    save_table(dq, "data_quality_before_after", SECTION)
    comp = pd.read_csv(C.TAB_DIR / "09_experiments" / "exp1_vs_exp2.csv", index_col=0)
    abl = pd.read_csv(C.TAB_DIR / "09_experiments" / "ablation_cumulative.csv", index_col=0)
    inv = pd.read_csv(C.TAB_DIR / "05_data_quality" / "problem_inventory.csv")

    rep = Report("00_SONUC_OZETI", "Proje Sonuç Özeti - Perakende Sepet ve Müşteri Segmentasyonu (GMM)")
    rep.p(f"**Veri seti:** Retail Store Sales (Dirty) – Kaggle ({C.DATASET_URL})  \n"
          f"**Problem türü:** Kümeleme (Clustering) – sepet ve müşteri segmentasyonu  \n"
          f"**Algoritma:** {C.MODEL_NAME} – `{C.GMM_PARAMS}`")
    rep.h("1. Veri setindeki problemler")
    rep.table(inv[["problem", "bulgu", "çözüm"]], index=False)
    rep.h("2. Veri kalitesinin karşılaştırılması (Duyuru Madde 8)")
    rep.table(dq)
    rep.h("3. Deney I vs Deney II (test verisi)")
    rep.table(comp, floatfmt=".4f")
    rep.h("4. Ek deney: kümülatif ablasyon")
    rep.table(abl, floatfmt=".3f")
    rep.h("5. Temel sonuçlar")
    for line in [
        "Ham veride GMM, segmentlerden birini tamamen eksik değer kodu (-1) üzerine kurar (NMI = 0.35). "
        "Model sepet davranışını değil, veri hatasını öğrenir.",
        "Ön işleme sonrası referans uzaydaki silhouette ~0.08'den ~0.40'a çıkar, Davies-Bouldin ~3.1'den ~0.77'ye iner. "
        "Segmentler sepet tutarı varyansının ~%77'sini açıklar (öncesinde ~%27). Eğitim süresi ~10 kat kısalır.",
        "En büyük katkıyı özellik seçimi yapar: bağlam özellikleri ve one-hot ikili kolonlar GMM'in "
        "segment olarak öğrendiği keskin tepeler yaratır. Normalizasyon tek başına performansı düşürebilir.",
        "Tam kovaryanslı GMM teoride ölçeklemeden etkilenmez. Pratikte reg_covar ve k-means başlangıcı "
        "nedeniyle etkilenir: Decimal scaling ve ölçeksiz veri kötü sonuç verir, Min-Max/Z/MAD ise eşdeğerdir.",
        "Eksik fiyatın deterministik onarımı (total/quantity) sıfır hatalıdır. İstatistiksel ve tahmin tabanlı doldurma "
        "yöntemleri ~9.3 birim hata yapar ve test segmentlerinin onarımla bulunan segmentlerle uyumunu ARI ≈ 0.74'e düşürür.",
        "Bulunan dört sepet segmenti: Ucuz–az adet, Ucuz–çok adet, Pahalı–az adet, Pahalı–çok adet. "
        "Sonuncusu sepetlerin ~%25'i olmasına rağmen cironun ~%50'sini oluşturur.",
        "Müşteri düzeyinde (25 müşteri) istatistiksel olarak güçlü bir ayrışma yoktur. Her müşteri her tür sepetten "
        "benzer oranlarda alır. Bu, verinin sentetik doğasıyla tutarlıdır.",
    ]:
        rep.bullet(line)
    rep.h("6. Modül raporları")
    for f, t in [("01_statistics", "İstatistiksel analiz"), ("02_visualization", "Temel görselleştirme"),
                 ("03_advanced_visualization", "İleri görselleştirme"), ("04_similarity", "Benzerlik/uzaklık"),
                 ("05_data_quality", "Veri problemleri"), ("06_cleaning", "Temizleme/bütünleştirme"),
                 ("07_transformation", "Normalizasyon/dönüştürme/ayrıklaştırma"),
                 ("08_reduction", "Veri indirgeme"), ("09_experiments", "Deneyler")]:
        rep.bullet(f"[{t}]({f}.md)")
    rep.save()
    print(dq.iloc[:, :2].to_string())


if __name__ == "__main__":
    run()
