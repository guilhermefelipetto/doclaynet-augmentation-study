#!/usr/bin/env python
"""Monta os quatro jsons do experimento de vazamento (split por documento vs
por página), partindo do mesmo subset de 10% usado na ablação.

Os dois braços têm exatamente o mesmo número de páginas de validação; o que
muda é só o critério do corte:
  - doc : documentos inteiros vão pro val; nenhum doc fica dos dois lados
  - page: páginas sorteadas uma a uma, ignorando o documento; quase toda
          página do val tem irmãs no train (esse é o vazamento a medir)

O manifesto registra quanto vazamento cada braço tem (% de páginas do val
cujo documento também aparece no train).

  python scripts/make_leakage_splits.py \
      --subset data/subsets/train_10pct_seed42.json \
      --val-frac 0.15 --seed 42 --out-dir data/subsets
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def write_coco(base, img_ids, path):
    img_ids = set(img_ids)
    sub = {k: v for k, v in base.items() if k not in ("images", "annotations")}
    sub["images"] = [im for im in base["images"] if im["id"] in img_ids]
    sub["annotations"] = [a for a in base["annotations"]
                          if a["image_id"] in img_ids]
    with open(path, "w") as f:
        json.dump(sub, f)
    return len(sub["images"]), len(sub["annotations"])


def leakage(base, val_ids):
    """% de páginas do val cujo doc também tem página fora do val."""
    val_ids = set(val_ids)
    docs_train = {im["doc_name"] for im in base["images"]
                  if im["id"] not in val_ids}
    shared = sum(1 for im in base["images"]
                 if im["id"] in val_ids and im["doc_name"] in docs_train)
    return round(shared / max(len(val_ids), 1) * 100, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="data/subsets")
    args = ap.parse_args()

    with open(args.subset) as f:
        base = json.load(f)
    images = base["images"]
    all_ids = [im["id"] for im in images]

    # braço doc: sorteia documentos inteiros, por categoria, até ~val_frac
    # das páginas daquela categoria (mesma lógica do sample_fraction)
    doc_imgs = defaultdict(list)
    doc_cat = {}
    for im in images:
        doc_imgs[im["doc_name"]].append(im["id"])
        doc_cat[im["doc_name"]] = im["doc_category"]
    cat_docs = defaultdict(list)
    for doc, cat in doc_cat.items():
        cat_docs[cat].append(doc)

    rng = random.Random(args.seed)
    val_doc_ids = []
    val_docs = []
    for cat in sorted(cat_docs):
        docs = sorted(cat_docs[cat])
        rng.shuffle(docs)
        budget = round(sum(len(doc_imgs[d]) for d in docs) * args.val_frac)
        cum = 0
        for d in docs:
            if cum >= budget:
                break
            val_docs.append(d)
            val_doc_ids.extend(doc_imgs[d])
            cum += len(doc_imgs[d])

    # braço page: mesmo número de páginas, sorteadas sem olhar o documento
    val_page_ids = rng.sample(all_ids, len(val_doc_ids))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for arm, val_ids in [("doc", val_doc_ids), ("page", val_page_ids)]:
        val_set = set(val_ids)
        train_ids = [i for i in all_ids if i not in val_set]
        for part, ids in [("train", train_ids), ("val", val_ids)]:
            path = out / f"split_{arm}_{part}.json"
            n_img, n_ann = write_coco(base, ids, path)
            files[f"{arm}_{part}"] = {"path": str(path), "images": n_img,
                                      "annotations": n_ann}
            print(f"split_{arm}_{part}: {n_img:,} imgs, {n_ann:,} anns")

    manifest = {
        "source": args.subset,
        "seed": args.seed,
        "val_frac_target": args.val_frac,
        "val_pages": len(val_doc_ids),
        "leakage_pct": {"doc": leakage(base, val_doc_ids),
                        "page": leakage(base, val_page_ids)},
        "val_docs_doc_arm": sorted(val_docs),
        "files": files,
    }
    mpath = out / "leakage_splits.manifest.json"
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nvazamento (% do val com doc também no train): "
          f"doc={manifest['leakage_pct']['doc']}%  "
          f"page={manifest['leakage_pct']['page']}%")
    print(f"manifesto: {mpath}")


if __name__ == "__main__":
    main()
