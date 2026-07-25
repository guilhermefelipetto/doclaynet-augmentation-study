#!/usr/bin/env python
"""Gera as figuras do artigo a partir dos csvs em results/.

  fig_ablation  - pontos de mAP/AP50/AP75 por família, com a banda média±sd
                  do baseline (3 seeds). Pontos, não barras: a escala não
                  começa em zero e barra truncada engana.
  fig_split     - barras agrupadas do experimento de vazamento (val interno
                  vs val oficial, braço doc vs page).
  fig_aug_examples - montagem das imagens de preview das famílias.

  python scripts/make_figures.py
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

BLUE = "#2a78d6"
ORANGE = "#eb6834"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
BAND = "#efeeea"

plt.rcParams.update({
    "font.size": 9, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED,
})


def fig_ablation():
    rows = list(csv.DictReader(open("results/ablation.csv")))
    base = [r for r in rows if r["aug"] == "none"]
    fams = ["photometric", "conv", "geometric", "all"]
    labels = {"photometric": "fotométrica", "conv": "convolução",
              "geometric": "geométrica", "all": "todas"}

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), dpi=150, sharey=True)
    for ax, metric in zip(axes, ["mAP", "AP50", "AP75"]):
        vals = [float(r[metric]) for r in base]
        m = sum(vals) / len(vals)
        sd = (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

        ax.axvspan(m - sd, m + sd, color=BAND, zorder=0)
        ax.axvline(m, color=MUTED, lw=1, ls="--", zorder=1)

        for i, fam in enumerate(fams):
            for r in rows:
                if r["aug"] != fam:
                    continue
                v = float(r[metric])
                ax.scatter(v, i, s=42, color=BLUE, zorder=3,
                           edgecolor="white", linewidth=1)
            # rótulo no ponto médio da família (as seeds de "all" quase coincidem)
            fam_vals = [float(r[metric]) for r in rows if r["aug"] == fam]
            fv = sum(fam_vals) / len(fam_vals)
            ax.annotate(f"{fv:.1f}".replace(".", ","), (fv, i), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=7.5, color=INK2)

        # mesma largura de janela (8 pts) nos três painéis, senão o ruído do
        # AP50 parece do tamanho do estrago no AP75
        allv = [float(r[metric]) for r in rows]
        mid = (min(allv) + max(allv)) / 2
        ax.set_xlim(mid - 4, mid + 4)

        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([labels[f] for f in fams])
        ax.set_ylim(-0.6, len(fams) - 0.4)
        ax.invert_yaxis()
        ax.set_title(f"{metric}  (baseline " + f"{m:.1f} ± {sd:.1f}".replace(".", ",") + ")",
                     fontsize=9, color=INK2, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
        ax.set_axisbelow(True)

    fig.suptitle("Ablação de data augmentation (10% do DocLayNet, val completo)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(f"results/fig_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("fig_ablation ok")


def fig_split():
    rows = list(csv.DictReader(open("results/split_leakage.csv")))
    val = {(r["arm"], r["eval_set"]): float(r["mAP"]) for r in rows}

    fig, ax = plt.subplots(figsize=(3.6, 2.7), dpi=150)
    arms = ["doc", "page"]
    series = [("val_interno", "val do próprio split", BLUE),
              ("val_oficial", "val oficial (neutro)", ORANGE)]
    w = 0.36
    for j, (key, label, color) in enumerate(series):
        xs = [i + (j - 0.5) * w for i in range(len(arms))]
        ys = [val[(a, key)] for a in arms]
        ax.bar(xs, ys, width=w - 0.03, color=color, label=label,
               edgecolor="white", linewidth=1, zorder=3)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.1f}".replace(".", ","), (x, y), textcoords="offset points",
                        xytext=(0, 3), ha="center", fontsize=8, color=INK2)

    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(["split por documento\n(vazamento 0%)",
                        "split por página\n(vazamento 99,8%)"])
    ax.set_ylabel("mAP@0.5:0.95")
    ax.set_ylim(0, 92)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"results/fig_split.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("fig_split ok")


def fig_aug_examples():
    fams = [("none", "original"), ("geometric", "geométrica"),
            ("photometric", "fotométrica"), ("conv", "convolução")]
    imgs = [Image.open(f"results/aug_preview/{f}.png") for f, _ in fams]
    w, h = imgs[0].size
    pad, cap = 8, 46
    board = Image.new("RGB", (len(imgs) * (w + pad) - pad, h + cap), "white")
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(board)
    for i, (im, (_, label)) in enumerate(zip(imgs, fams)):
        x = i * (w + pad)
        board.paste(im, (x, 0))
        draw.text((x + w // 2, h + cap // 2), label, fill=INK2,
                  font=font, anchor="mm")
    board.save("results/fig_aug_examples.png")
    print("fig_aug_examples ok")


if __name__ == "__main__":
    fig_ablation()
    fig_split()
    fig_aug_examples()
