#!/usr/bin/env python
"""Figura da curva de aprendizado do baseline (mAP x iterações) para o artigo.

Lê o metrics.json do Detectron2 e plota o mAP@0.5:0.95 (val completo) ao longo
das iterações, com linha de referência do resultado do paper (100% dos dados).

Uso:
  python scripts/plot_learning_curve.py \
      --metrics output/baseline_10pct_seed42/metrics.json \
      --out results/fig_learning_curve
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

PAPER_MAP = 72.4  # Mask R-CNN R50 com 100% dos dados (tabela do paper, test)
BLUE = "#2a78d6"
GRAY = "#898781"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True, help="prefixo de saída (gera .png e .pdf)")
    ap.add_argument("--frac", default="10%")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.metrics)]
    pts = [(r["iteration"] + 1, r["bbox/AP"]) for r in rows if "bbox/AP" in r]
    pts.sort()
    xs, ys = zip(*pts)
    final = ys[-1]

    plt.rcParams.update({
        "font.size": 11, "font.family": "DejaVu Sans",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#4B5563", "axes.linewidth": 0.8,
    })
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)

    ax.axhline(PAPER_MAP, color=GRAY, ls="--", lw=1.2, zorder=1)
    ax.text(xs[-1], PAPER_MAP + 0.7,
            "Paper: " + f"{PAPER_MAP:.1f}".replace(".", ",") + "  (100% dos dados)",
            ha="right", va="bottom", color="#6B7280", fontsize=9.5)

    ax.plot(xs, ys, color=BLUE, lw=2, zorder=3)
    ax.scatter(xs, ys, color=BLUE, s=42, zorder=4, edgecolor="white", linewidth=1.2)
    ax.annotate(f"{final:.1f}".replace(".", ","), (xs[-1], ys[-1]),
                textcoords="offset points", xytext=(8, -4),
                color=BLUE, fontweight="bold", fontsize=11)

    ax.grid(axis="y", color="#E5E7EB", lw=0.8, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xlabel("Iterações de treino")
    ax.set_ylabel("mAP@0.5:0.95 (val)")
    ax.set_title(f"Curva de aprendizado (Mask R-CNN R50, {args.frac} do DocLayNet)",
                 fontsize=12, pad=12, loc="left")
    ax.set_ylim(40, 76)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
    ax.margins(x=0.06)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", bbox_inches="tight")
    print(f"salvo: {args.out}.png / {args.out}.pdf")
    print(f"pontos: {list(zip(xs, [round(y,1) for y in ys]))}")


if __name__ == "__main__":
    main()
