#!/usr/bin/env python
"""Treina o Mask R-CNN R50-FPN do model zoo no DocLayNet reduzido, no mesmo
setup do paper (pesos pré-treinados no COCO, avaliação bbox mAP@0.5:0.95).

Tudo que importa pra comparar rodadas fica no output-dir: config.yaml (config
resolvida), run_manifest.json (hiperparâmetros + seed + versões), metrics.json
(curvas) e model_final.pth. Pra comparação valer, só a variável sob teste
(--aug, --seed) muda entre rodadas.

Exemplo:
  python scripts/train_baseline.py \
      --train-json data/subsets/train_10pct_seed42.json \
      --val-json   data/DocLayNet_core/COCO/val.json \
      --img-root   data/DocLayNet_core/PNG \
      --output-dir output/abl_none_s42 --aug none --seed 42

--sanity roda 60 iterações só pra testar o pipeline ponta a ponta.
"""
import argparse
import json
import os
import platform
from datetime import datetime

import torch
import detectron2
from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import (MetadataCatalog, DatasetMapper,
                             build_detection_train_loader)
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer, default_setup, launch
from detectron2.evaluation import COCOEvaluator
from detectron2.utils.events import CommonMetricPrinter, JSONWriter

from augmentations import build_augmentations

ZOO_CONFIG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"

# 11 classes de layout do DocLayNet, na ordem dos category_id 1..11
DOCLAYNET_CLASSES = [
    "Caption", "Footnote", "Formula", "List-item", "Page-footer",
    "Page-header", "Picture", "Section-header", "Table", "Text", "Title",
]


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "eval")
        # a métrica do paper é AP de detecção (bbox), não de máscara
        return COCOEvaluator(dataset_name, tasks=("bbox",),
                             distributed=True, output_dir=output_folder)

    def build_writers(self):
        # sem o writer de tensorboard: ele quebra com torch 1.10 + setuptools
        # novo, e o metrics.json do JSONWriter já dá as curvas
        return [CommonMetricPrinter(self.max_iter),
                JSONWriter(os.path.join(self.cfg.OUTPUT_DIR, "metrics.json"))]

    @classmethod
    def build_train_loader(cls, cfg):
        family = cfg.INPUT.AUG_FAMILY
        augs = build_augmentations(family, cfg, is_train=True)
        # rotação/escala mexem nas caixas, então recalculo as boxes das máscaras
        recompute = family in ("geometric", "all")
        mapper = DatasetMapper(cfg, is_train=True, augmentations=augs,
                               recompute_boxes=recompute)
        return build_detection_train_loader(cfg, mapper=mapper)


def register_datasets(args):
    for name, json_path in [("dln_train", args.train_json),
                            ("dln_val", args.val_json)]:
        if name in MetadataCatalog.list():
            continue
        register_coco_instances(name, {}, json_path, args.img_root)
        MetadataCatalog.get(name).thing_classes = DOCLAYNET_CLASSES


def build_cfg(args):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(ZOO_CONFIG))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(ZOO_CONFIG)
    cfg.DATASETS.TRAIN = ("dln_train",)
    cfg.DATASETS.TEST = ("dln_val",)
    cfg.DATALOADER.NUM_WORKERS = args.num_workers
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(DOCLAYNET_CLASSES)

    cfg.SOLVER.IMS_PER_BATCH = args.ims_per_batch
    cfg.SOLVER.BASE_LR = args.base_lr
    cfg.SOLVER.MAX_ITER = args.max_iter
    cfg.SOLVER.STEPS = args.steps
    cfg.SOLVER.WARMUP_ITERS = args.warmup
    cfg.SOLVER.CHECKPOINT_PERIOD = args.checkpoint_period
    cfg.TEST.EVAL_PERIOD = args.eval_period
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = args.output_dir

    # espelhar documento não faz sentido, então o flip padrão do Detectron2
    # fica desligado; as augmentations são montadas em Trainer.build_train_loader
    cfg.INPUT.RANDOM_FLIP = "none"
    cfg.set_new_allowed(True)
    cfg.INPUT.AUG_FAMILY = args.aug

    if args.sanity:
        cfg.SOLVER.MAX_ITER = 60
        cfg.SOLVER.STEPS = []
        cfg.SOLVER.IMS_PER_BATCH = min(args.ims_per_batch, 2)
        cfg.TEST.EVAL_PERIOD = 0
        cfg.SOLVER.CHECKPOINT_PERIOD = 999999
    cfg.freeze()
    return cfg


def write_manifest(cfg, args):
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "mode": "sanity" if args.sanity else "train",
        "zoo_config": ZOO_CONFIG,
        "seed": cfg.SEED,
        "datasets": {"train_json": args.train_json, "val_json": args.val_json,
                     "img_root": args.img_root},
        "hyperparams": {
            "ims_per_batch": cfg.SOLVER.IMS_PER_BATCH,
            "base_lr": cfg.SOLVER.BASE_LR,
            "max_iter": cfg.SOLVER.MAX_ITER,
            "steps": list(cfg.SOLVER.STEPS),
            "warmup_iters": cfg.SOLVER.WARMUP_ITERS,
            "num_classes": cfg.MODEL.ROI_HEADS.NUM_CLASSES,
            "eval_period": cfg.TEST.EVAL_PERIOD,
            "aug_family": cfg.INPUT.AUG_FAMILY,
            "random_flip": cfg.INPUT.RANDOM_FLIP,
        },
        "num_gpus": args.num_gpus,
        "env": {
            "torch": torch.__version__, "detectron2": detectron2.__version__,
            "cuda": torch.version.cuda, "python": platform.python_version(),
            "gpus": gpus,
        },
    }
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(cfg.OUTPUT_DIR, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(args):
    register_datasets(args)
    cfg = build_cfg(args)
    default_setup(cfg, args)  # cria o output dir e salva a config.yaml resolvida
    if args.num_gpus <= 1 or torch.distributed.get_rank() == 0:
        m = write_manifest(cfg, args)
        print("hiperparâmetros desta rodada:")
        print(json.dumps(m["hyperparams"], indent=2))

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--val-json", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--output-dir", required=True)
    # defaults = a config fixa dos experimentos (batch 16 -> LR 0.02, regra linear)
    ap.add_argument("--ims-per-batch", type=int, default=16)
    ap.add_argument("--base-lr", type=float, default=0.02)
    ap.add_argument("--max-iter", type=int, default=15000)
    ap.add_argument("--steps", type=int, nargs="*", default=[10000, 13500])
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--eval-period", type=int, default=0,
                    help="0 = avalia só no final (mais rápido)")
    ap.add_argument("--checkpoint-period", type=int, default=999999)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug", default="none",
                    choices=["none", "geometric", "photometric", "conv", "all"],
                    help="família de augmentation (none = baseline)")
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sanity", action="store_true",
                    help="rodada curta só p/ verificar o pipeline ponta a ponta")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    launch(main, args.num_gpus, num_machines=1, machine_rank=0,
           dist_url="auto", args=(args,))
