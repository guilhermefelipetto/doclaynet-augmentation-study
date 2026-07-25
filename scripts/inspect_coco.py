#!/usr/bin/env python
"""Olhada geral nos jsons COCO do DocLayNet antes de treinar: contagens por
split, campos extras que o DocLayNet põe em cada 'image' (doc_name,
doc_category, page_no) e distribuição de classes. Em particular, confirma a
chave documento->página que o experimento de split usa.

    python scripts/inspect_coco.py --coco-dir data/DocLayNet_core/COCO
"""
import argparse
import json
from collections import Counter
from pathlib import Path


def load(split_path: Path) -> dict:
    with open(split_path) as f:
        return json.load(f)


def inspect_split(name: str, data: dict) -> dict:
    imgs = data["images"]
    anns = data["annotations"]
    cats = {c["id"]: c["name"] for c in data["categories"]}

    print(f"\n--- split {name} ---")
    print(f"  imagens     : {len(imgs):,}")
    print(f"  anotações   : {len(anns):,}")
    print(f"  categorias  : {len(cats)}")

    sample = imgs[0]
    print(f"\n  campos por 'image': {sorted(sample.keys())}")
    print(f"  exemplo image[0]:")
    for k in sorted(sample.keys()):
        v = sample[k]
        print(f"    {k:16s} = {v!r}")

    doc_key = "doc_name" if "doc_name" in sample else None
    if doc_key:
        docs = Counter(im[doc_key] for im in imgs)
        pages = list(docs.values())
        print(f"\n  documentos únicos ('{doc_key}') : {len(docs):,}")
        print(f"  páginas/documento  : min={min(pages)} max={max(pages)} "
              f"média={sum(pages)/len(pages):.1f}")
        multi = sum(1 for p in pages if p > 1)
        print(f"  docs multi-página  : {multi:,} de {len(docs):,} "
              f"({multi/len(docs)*100:.0f}%)")

    if "doc_category" in sample:
        dc = Counter(im["doc_category"] for im in imgs)
        print(f"\n  páginas por doc_category:")
        for cat, n in dc.most_common():
            print(f"    {cat:22s} {n:6,} ({n/len(imgs)*100:4.1f}%)")

    per_cat = Counter(a["category_id"] for a in anns)
    print(f"\n  anotações por classe de layout:")
    for cid in sorted(cats):
        n = per_cat.get(cid, 0)
        print(f"    {cid:2d} {cats[cid]:16s} {n:8,} "
              f"({n/max(len(anns),1)*100:4.1f}%)")

    return {
        "split": name,
        "images": len(imgs),
        "annotations": len(anns),
        "categories": cats,
        "documents": len(set(im[doc_key] for im in imgs)) if doc_key else None,
        "doc_key": doc_key,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco-dir", required=True,
                    help="pasta com train.json / val.json / test.json")
    args = ap.parse_args()

    coco = Path(args.coco_dir)
    summary = {}
    for split in ["train", "val", "test"]:
        p = coco / f"{split}.json"
        if not p.exists():
            print(f"[aviso] {p} não encontrado, pulando")
            continue
        summary[split] = inspect_split(split, load(p))

    print("\n--- resumo ---")
    cat_sets = {s: tuple(sorted(v["categories"].items()))
                for s, v in summary.items()}
    same = len(set(cat_sets.values())) == 1
    print(f"  categorias idênticas entre splits: {same}")
    tot_img = sum(v["images"] for v in summary.values())
    tot_ann = sum(v["annotations"] for v in summary.values())
    print(f"  total imagens: {tot_img:,} | total anotações: {tot_ann:,}")
    if summary:
        any_split = next(iter(summary.values()))
        print(f"  chave documento->página: '{any_split['doc_key']}'")


if __name__ == "__main__":
    main()
