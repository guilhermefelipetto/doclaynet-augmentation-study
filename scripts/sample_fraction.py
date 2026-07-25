#!/usr/bin/env python
"""Tira uma fração do DocLayNet por documento inteiro: ou todas as páginas de
um PDF entram, ou nenhuma. Isso deixa a base limpa pro experimento de split
doc vs página. A amostra é estratificada por doc_category (mesma mistura de
tipos do dataset cheio) e a ordem dos documentos é embaralhada com seed fixa.

Documento maior que a cota inteira da sua categoria fica de fora e é anotado
no manifesto (caso do refman-8.0-en.pdf: 5.579 páginas, ~8% do train;
se entrasse, dominaria a amostra sozinho).

Gera <out>.json (subset COCO) e <out>.manifest.json com a proveniência toda:
seed, fração, documentos escolhidos e excluídos, contagens por categoria e
por classe.

  python scripts/sample_fraction.py \
      --coco data/DocLayNet_core/COCO/train.json \
      --fraction 0.10 --seed 42 --out data/subsets/train_10pct_seed42
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True, help="COCO json de origem (ex.: train.json)")
    ap.add_argument("--fraction", type=float, required=True, help="fração alvo de IMAGENS (0-1)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, help="prefixo de saída (sem extensão)")
    args = ap.parse_args()

    with open(args.coco) as f:
        coco = json.load(f)

    images = coco["images"]
    # doc_name -> lista de image ids ; doc_name -> doc_category
    doc_imgs = defaultdict(list)
    doc_cat = {}
    for im in images:
        doc_imgs[im["doc_name"]].append(im["id"])
        doc_cat[im["doc_name"]] = im["doc_category"]

    # agrupa documentos por categoria
    cat_docs = defaultdict(list)
    for doc, cat in doc_cat.items():
        cat_docs[cat].append(doc)

    rng = random.Random(args.seed)
    selected_docs = []
    excluded_oversize = []
    per_cat_report = {}

    for cat in sorted(cat_docs):
        docs = sorted(cat_docs[cat])  # ordena antes do shuffle p/ ser reprodutível
        rng.shuffle(docs)
        cat_total = sum(len(doc_imgs[d]) for d in docs)
        budget = round(cat_total * args.fraction)
        # docs maiores que a cota inteira saem sempre, independente do sorteio
        fillable = []
        for d in docs:
            if len(doc_imgs[d]) > budget:
                excluded_oversize.append({"doc": d, "pages": len(doc_imgs[d]),
                                          "cat": cat, "budget": budget})
            else:
                fillable.append(d)
        # pega docs na ordem sorteada até cruzar a cota (passa dela no máximo
        # por 1 documento)
        cum = 0
        chosen = []
        for d in fillable:
            if cum >= budget:
                break
            chosen.append(d)
            cum += len(doc_imgs[d])
        selected_docs.extend(chosen)
        per_cat_report[cat] = {
            "docs_total": len(docs), "docs_sel": len(chosen),
            "imgs_total": cat_total, "imgs_sel": cum,
            "budget": budget, "achieved_frac": round(cum / cat_total, 4),
        }

    selected_docs_set = set(selected_docs)
    sel_img_ids = set()
    for d in selected_docs:
        sel_img_ids.update(doc_imgs[d])

    # filtra images e annotations
    sub_images = [im for im in images if im["id"] in sel_img_ids]
    sub_anns = [a for a in coco["annotations"] if a["image_id"] in sel_img_ids]

    # monta o subset COCO preservando chaves extras (info, licenses, categories...)
    subset = {k: v for k, v in coco.items() if k not in ("images", "annotations")}
    subset["images"] = sub_images
    subset["annotations"] = sub_anns

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path = out.with_suffix(".json")
    with open(json_path, "w") as f:
        json.dump(subset, f)

    # manifesto de proveniência
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    cls_full = Counter(a["category_id"] for a in coco["annotations"])
    cls_sub = Counter(a["category_id"] for a in sub_anns)
    manifest = {
        "source": args.coco,
        "seed": args.seed,
        "fraction_target": args.fraction,
        "strategy": "whole-document, stratified by doc_category, stop-at-budget, exclude oversize docs (single doc > category budget)",
        "totals": {
            "images_full": len(images), "images_sampled": len(sub_images),
            "achieved_image_fraction": round(len(sub_images) / len(images), 4),
            "annotations_full": len(coco["annotations"]),
            "annotations_sampled": len(sub_anns),
            "docs_full": len(doc_imgs), "docs_sampled": len(selected_docs),
        },
        "per_category": per_cat_report,
        "excluded_oversize": excluded_oversize,
        "class_distribution": {
            cats[cid]: {
                "full_pct": round(cls_full[cid] / max(sum(cls_full.values()), 1) * 100, 2),
                "sample_pct": round(cls_sub[cid] / max(sum(cls_sub.values()), 1) * 100, 2),
                "sample_count": cls_sub[cid],
            } for cid in sorted(cats)
        },
        "selected_doc_names": sorted(selected_docs_set),
    }
    with open(out.with_suffix(".manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # resumo no stdout
    t = manifest["totals"]
    print(f"origem            : {args.coco}")
    print(f"seed / fração     : {args.seed} / {args.fraction}")
    print(f"imagens           : {t['images_sampled']:,} de {t['images_full']:,} "
          f"({t['achieved_image_fraction']*100:.2f}%)")
    print(f"anotações         : {t['annotations_sampled']:,} de {t['annotations_full']:,}")
    print(f"documentos        : {t['docs_sampled']:,} de {t['docs_full']:,}")
    print(f"docs excluídos por serem oversize (1 doc > cota da categoria): {len(excluded_oversize)}")
    for e in excluded_oversize:
        print(f"    - {e['doc']} ({e['pages']} págs, cat {e['cat']}, cota {e['budget']})")
    print("\nfração atingida por categoria:")
    for cat, r in sorted(per_cat_report.items()):
        print(f"  {cat:22s} {r['imgs_sel']:5,}/{r['imgs_total']:5,} "
              f"= {r['achieved_frac']*100:4.1f}%  ({r['docs_sel']}/{r['docs_total']} docs)")
    print(f"\nsalvo: {json_path}")
    print(f"manifesto: {out.with_suffix('.manifest.json')}")


if __name__ == "__main__":
    main()
