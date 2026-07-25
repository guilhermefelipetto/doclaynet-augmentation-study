"""Junta o mAP final de cada rodada de output/abl_* numa tabela.

  python scripts/collect_results.py            # imprime a tabela
  python scripts/collect_results.py --csv results/ablation.csv
"""
import argparse
import glob
import json
import os


def last_eval(metrics_path):
    last = None
    for line in open(metrics_path):
        r = json.loads(line)
        if "bbox/AP" in r:
            last = r
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    rows = []
    for d in sorted(glob.glob("output/abl_*")):
        mpath = os.path.join(d, "metrics.json")
        if not os.path.exists(mpath):
            continue
        ev = last_eval(mpath)
        man = json.load(open(os.path.join(d, "run_manifest.json")))
        if ev is None:
            print(f"{os.path.basename(d)}: sem avaliacao ainda")
            continue
        rows.append({
            "run": os.path.basename(d),
            "aug": man["hyperparams"].get("aug_family", "?"),
            "seed": man["seed"],
            "iter": ev["iteration"],
            "mAP": round(ev["bbox/AP"], 2),
            "AP50": round(ev["bbox/AP50"], 2),
            "AP75": round(ev["bbox/AP75"], 2),
            "done": os.path.exists(os.path.join(d, "done")),
        })

    if not rows:
        print("nenhuma rodada encontrada em output/abl_*")
        return

    cols = list(rows[0])
    print(" | ".join(f"{c:>12}" for c in cols))
    for r in rows:
        print(" | ".join(f"{str(r[c]):>12}" for c in cols))

    # media e desvio dos baselines, se ja houver mais de um
    base = [r["mAP"] for r in rows if r["aug"] == "none" and r["done"]]
    if len(base) > 1:
        m = sum(base) / len(base)
        sd = (sum((x - m) ** 2 for x in base) / (len(base) - 1)) ** 0.5
        print(f"\nbaseline (n={len(base)}): {m:.2f} +- {sd:.2f}")

    if args.csv:
        import csv
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"salvo em {args.csv}")


if __name__ == "__main__":
    main()
