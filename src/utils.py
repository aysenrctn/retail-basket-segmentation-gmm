"""
utils.py
========
Tüm modüllerin ortak kullandığı yardımcılar:
  * grafik stili ve kaydetme
  * tablo kaydetme (CSV + Markdown)
  * süre ölçümü
  * bulgu raporu (Markdown) yazıcısı
"""
import time
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")  # ekran açmadan dosyaya çizim
import matplotlib.pyplot as plt
import pandas as pd

from . import config as C


def set_style():
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": C.FIG_DPI,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "figure.autolayout": False,
    })


def savefig(fig, name, section):
    """Grafiği outputs/figures/<section>/<name>.png olarak kaydeder."""
    folder = C.FIG_DIR / section
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_table(df, name, section, index=True, floatfmt=".4f"):
    """Tabloyu hem CSV hem Markdown olarak kaydeder (sunuma kolay aktarım)."""
    folder = C.TAB_DIR / section
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=index, encoding="utf-8-sig")
    try:
        md = df.to_markdown(index=index, floatfmt=floatfmt)
    except Exception:
        md = df.to_string(index=index)
    (folder / f"{name}.md").write_text(md, encoding="utf-8")
    return df


@contextmanager
def timer(label=None, store=None):
    """with timer('adım', store=dict) -> geçen süreyi saniye olarak kaydeder."""
    t0 = time.perf_counter()
    yield
    dt = time.perf_counter() - t0
    if store is not None and label is not None:
        store[label] = dt
    if label:
        print(f"    [süre] {label}: {dt:.2f} sn")


def banner(title):
    line = "=" * 78
    print(f"\n{line}\n  {title}\n{line}")


class Report:
    """Her modülün bulgularını Markdown dosyasına yazan küçük yardımcı.

    Sunum hazırlanırken her grafiğin/tablonun ne anlama geldiği bu
    dosyalardan doğrudan okunabilir (Duyuru Madde 9: grafikler yorumlanmalı).
    """

    def __init__(self, name, title):
        self.path = C.REP_DIR / f"{name}.md"
        self.lines = [f"# {title}\n"]

    def h(self, text, level=2):
        self.lines.append(f"\n{'#' * level} {text}\n")

    def p(self, text):
        self.lines.append(f"{text}\n")

    def bullet(self, text):
        self.lines.append(f"- {text}")

    def table(self, df, index=True, floatfmt=".4f"):
        try:
            self.lines.append("\n" + df.to_markdown(index=index, floatfmt=floatfmt) + "\n")
        except Exception:
            self.lines.append("\n```\n" + df.to_string(index=index) + "\n```\n")

    def fig(self, path, caption=""):
        rel = path.relative_to(C.ROOT).as_posix()
        self.lines.append(f"\n![{caption}](../../{rel})\n*{caption}*\n")

    def save(self):
        self.path.write_text("\n".join(self.lines), encoding="utf-8")
        print(f"    [rapor] {self.path.relative_to(C.ROOT)}")
