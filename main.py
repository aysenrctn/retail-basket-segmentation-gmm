"""
main.py - Projenin tamamını veya tek bir modülünü çalıştırır.

Kullanım:
    python main.py                 # tüm modüller sırayla (~4-5 dk)
    python main.py --stage stats   # yalnızca bir modül
    python main.py --quick         # özellik seçimi deneyi atlanır (~1.5 dk)

Modüller (stage adları):
    stats       1  İstatistiksel analiz
    viz         2  Temel görselleştirme
    advviz      3  İleri düzey görselleştirme
    similarity  4  Benzerlik ve uzaklık ölçümleri
    quality     5  Veri problemlerinin belirlenmesi
    clean       6  Veri temizleme ve bütünleştirme
    transform   7  Normalizasyon, dönüştürme, ayrıklaştırma
    reduction   8  Veri indirgeme ve boyut indirgeme
    experiments 9  Deney I, Deney II ve ek deneyler (GMM)
    report      10 Sonuç özeti
    presentation 11 PPTX sunum (outputs/sunum/)
    presentation_en  İngilizce sunum (yalnızca adıyla çalışır, "all" içinde değil; ~5 dk)
"""
import argparse
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # Windows konsolunda Türkçe karakterler

from src import (advanced_visualization, cleaning, config, data_quality, experiments,
                 presentation, presentation_en, reduction, report, similarity, statistics_analysis,
                 transformation, visualization)

STAGES = {
    "stats": statistics_analysis.run,
    "viz": visualization.run,
    "advviz": advanced_visualization.run,
    "similarity": similarity.run,
    "quality": data_quality.run,
    "clean": cleaning.run,
    "transform": transformation.run,
    "reduction": reduction.run,
    "experiments": experiments.run,
    "report": report.run,
    "presentation": presentation.run,
}
EXTRA_STAGES = {"presentation_en": presentation_en.run}  # tam hatta dahil değil


def main():
    ap = argparse.ArgumentParser(description="Veri Madenciliği Projesi - GMM ile sepet segmentasyonu")
    ap.add_argument("--stage", choices=list(STAGES) + list(EXTRA_STAGES) + ["all"], default="all")
    ap.add_argument("--quick", action="store_true", help="uzun süren özellik seçimi deneyini atla")
    args = ap.parse_args()
    config.ensure_dirs()
    t0 = time.perf_counter()
    every = {**STAGES, **EXTRA_STAGES}
    stages = STAGES if args.stage == "all" else {args.stage: every[args.stage]}
    for name, fn in stages.items():
        t = time.perf_counter()
        fn(quick=args.quick) if name == "experiments" else fn()
        print(f"  ✓ {name} tamamlandı ({time.perf_counter() - t:.1f} sn)")
    print(f"\nToplam süre: {time.perf_counter() - t0:.1f} sn")
    print(f"Çıktılar: {config.OUT}")


if __name__ == "__main__":
    main()
