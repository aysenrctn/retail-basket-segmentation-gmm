"""
config.py
=========
Projenin tüm sabitleri tek bir yerde tutulur. Böylece bir parametre
(ör. GMM bileşen sayısı) değiştirilmek istendiğinde tek bir satır düzenlenir
ve Deney I ile Deney II'nin AYNI parametreleri kullanması garanti edilir.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Dizinler
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "retail_store_sales.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"
TAB_DIR = OUT / "tables"
REP_DIR = OUT / "reports"

DATASET_URL = "https://www.kaggle.com/datasets/ahmedmohamed2003/retail-store-sales-dirty-for-data-cleaning"

# --------------------------------------------------------------------------
# Kolon isimleri (ham veri -> kod içinde kullanılan kısa isimler)
# --------------------------------------------------------------------------
RENAME_MAP = {
    "Transaction ID": "transaction_id",
    "Customer ID": "customer_id",
    "Category": "category",
    "Item": "item",
    "Price Per Unit": "price",
    "Quantity": "quantity",
    "Total Spent": "total_spent",
    "Payment Method": "payment_method",
    "Location": "location",
    "Transaction Date": "date",
    "Discount Applied": "discount",
}

# Kümeleme (gözetimsiz öğrenme) problemi olduğu için hedef değişken YOKTUR.
# total_spent, sepet tutarını gösteren ana sayısal değişkendir.
AMOUNT = "total_spent"
NUMERIC_COLS = ["price", "quantity", "total_spent"]
CATEGORICAL_COLS = ["customer_id", "category", "item", "payment_method", "location"]
BINARY_COLS = ["discount"]
DATE_COL = "date"
ID_COL = "transaction_id"

# Item kodundaki kategori soneki -> kategori (tutarlılık denetimi için)
ITEM_SUFFIX_TO_CATEGORY = {
    "BEV": "Beverages",
    "BUT": "Butchers",
    "CEA": "Computers and electric accessories",
    "EHE": "Electric household essentials",
    "FOOD": "Food",
    "FUR": "Furniture",
    "MILK": "Milk Products",
    "PAT": "Patisserie",
}

# Kavram hiyerarşisi (Concept Hierarchy): Kategori -> Departman
CATEGORY_TO_DEPARTMENT = {
    "Beverages": "Gıda & İçecek",
    "Butchers": "Gıda & İçecek",
    "Food": "Gıda & İçecek",
    "Milk Products": "Gıda & İçecek",
    "Patisserie": "Gıda & İçecek",
    "Computers and electric accessories": "Ev & Elektronik",
    "Electric household essentials": "Ev & Elektronik",
    "Furniture": "Ev & Elektronik",
}

# --------------------------------------------------------------------------
# Deney protokolü (Deney I ve Deney II için ORTAK)
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
VALID_SIZE = 0.20   # eğitim verisinin bu kadarı, ek deneylerde seçim (doğrulama) için ayrılır
SIL_SAMPLE = 4000   # silhouette O(n²) olduğu için en fazla bu kadar gözlemle hesaplanır

# Problem türü: KÜMELEME (Clustering) - perakende sepet ve müşteri segmentasyonu
# Seçilen algoritma: Gaussian Mixture Model (GMM)
# Parametreler iki deneyde de birebir aynıdır (Duyuru Madde 6.3).
PROBLEM = "Clustering"
MODEL_NAME = "Gaussian Mixture Model"
N_SEGMENTS = 4  # Bileşen (segment) sayısı: BIC analizi ile seçilir (bkz. experiments.select_k)
GMM_PARAMS = {
    "n_components": N_SEGMENTS,  # karışımdaki Gauss bileşeni (= segment) sayısı
    "covariance_type": "full",   # her bileşenin kendi tam kovaryans matrisi (eğik elipsler)
    "n_init": 5,                 # EM algoritması 5 farklı başlangıçla çalışır, en iyisi seçilir
    "max_iter": 300,             # EM için en fazla iterasyon
    "tol": 1e-3,                 # log-olabilirlik artışı bunun altına düşünce dur
    "reg_covar": 1e-2,           # kovaryans köşegenine eklenen düzenleme terimi. Fiyat (25 değer) ve adet
                                 # (10 değer) KESİKLİ olduğu için GMM bileşenleri tek bir değer üzerine
                                 # çökebilir (varyans→0, olabilirlik→∞). 1e-2 bunu engeller.
    "init_params": "kmeans",     # başlangıç ortalamaları k-means ile
    "random_state": RANDOM_STATE,
}
# Müşteri düzeyi (25 müşteri) için ikinci seviye segmentasyon (n_components BIC ile seçilir)
CUSTOMER_GMM_PARAMS = {"n_components": 2, "covariance_type": "diag", "n_init": 10,
                       "random_state": RANDOM_STATE}

# --------------------------------------------------------------------------
# Görselleştirme
# --------------------------------------------------------------------------
# Renk körlüğü (CVD) testinden geçmiş kategorik palet (sabit sıra, döngü yok).
# Önce/sonra karşılaştırmalarında ilk iki slot (mavi/turuncu) kullanılır.
PALETTE = {
    "before": "#f47230",   # ön işleme öncesi (turuncu)
    "after": "#257de0",    # ön işleme sonrası (mavi)
    "neutral": "#8c8c8c",
    "accent": "#00b894",
    "good": "#008a17",
    "bad": "#ec4647",
}
CATEGORY_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                   "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# Grafik başına farklı ama uyumlu renkler: her tema (ana renk, vurgu rengi) çiftidir.
# Çiftlerin hepsi renk körlüğü (CVD) ayrımı ve normal görüş ayrımı testinden geçti.
# Önce/sonra grafiklerinde vurgu (sıcak) = önce, ana (soğuk) = sonra.
THEMES = [
    ("#12a594", "#ef6a4c"),   # turkuaz  + mercan
    ("#6a4ce2", "#e8a317"),   # mor      + altın
    ("#2f5bd3", "#d94a8c"),   # çivit    + gül
    ("#2f9e44", "#9c36b5"),   # yeşil    + erik
    ("#0b84a5", "#f08c2e"),   # okyanus  + kehribar
    ("#8f5bd6", "#19a7a0"),   # lila     + su yeşili
]


def theme(i):
    """i. grafiğin renk çifti: (ana, vurgu). Sıra sabittir, 6'dan sonra baştan döner."""
    return THEMES[i % len(THEMES)]


SEQ_CMAP = "Blues"      # büyüklük (magnitude): tek ton, açık -> koyu
# Isı haritaları için sırayla kullanılan sıralı (açık -> koyu) renk skalaları
SEQ_CMAPS = ["Blues", "Purples", "BuGn", "PuBu", "Greens", "RdPu"]


def seq(i):
    return SEQ_CMAPS[i % len(SEQ_CMAPS)]
DIV_CMAP = "RdBu_r"     # korelasyon (polarite): iki ton + nötr orta nokta
FIG_DPI = 150


def ensure_dirs():
    for d in (DATA_PROCESSED, FIG_DIR, TAB_DIR, REP_DIR):
        d.mkdir(parents=True, exist_ok=True)
