"""Aplica cada família de augmentation numa página e salva a imagem com as
caixas desenhadas, pra conferir no olho que tudo bate (principalmente que as
caixas acompanham a imagem quando ela é rotacionada/escalada).

  python scripts/preview_aug.py --img-root data/DocLayNet_core/PNG \
      --train-json data/subsets/train_10pct_seed42.json --out results/aug_preview
"""
import argparse
import copy
import os
import random

import numpy as np
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog, DatasetMapper
from detectron2.data.datasets import register_coco_instances
from detectron2.utils.visualizer import Visualizer
from PIL import Image

from augmentations import build_augmentations

CLASSES = ["Caption", "Footnote", "Formula", "List-item", "Page-footer",
           "Page-header", "Picture", "Section-header", "Table", "Text", "Title"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--out", default="results/aug_preview")
    args = ap.parse_args()

    register_coco_instances("dln_train", {}, args.train_json, args.img_root)
    MetadataCatalog.get("dln_train").thing_classes = CLASSES
    meta = MetadataCatalog.get("dln_train")

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(
        "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))

    data = DatasetCatalog.get("dln_train")
    # pego uma página com bastante caixa, dá pra ver melhor
    sample = max(data[:80], key=lambda d: len(d["annotations"]))
    os.makedirs(args.out, exist_ok=True)

    for fam in ["none", "geometric", "photometric", "conv", "all"]:
        random.seed(0)
        np.random.seed(0)
        # prob=1: no treino cada op tem ~50% de chance, mas aqui força tudo
        # pra dar pra enxergar o efeito
        augs = build_augmentations(fam, cfg, is_train=True, prob=1.0)
        mapper = DatasetMapper(cfg, is_train=True, augmentations=augs,
                               recompute_boxes=fam in ("geometric", "all"),
                               image_format="BGR")
        out = mapper(copy.deepcopy(sample))
        inst = out["instances"]
        img = out["image"].numpy().transpose(1, 2, 0)[:, :, ::-1]  # CHW BGR -> HWC RGB

        vis = Visualizer(img, metadata=meta, scale=1.0)
        drawn = vis.overlay_instances(
            boxes=inst.gt_boxes,
            labels=[CLASSES[i] for i in inst.gt_classes.tolist()],
        )
        path = f"{args.out}/{fam}.png"
        Image.fromarray(drawn.get_image()).save(path)
        print(f"{fam:11s} -> {path}  ({len(inst)} caixas, img {img.shape[1]}x{img.shape[0]})")


if __name__ == "__main__":
    main()
