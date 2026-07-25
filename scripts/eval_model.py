#!/usr/bin/env python
"""Avalia um modelo já treinado em qualquer json COCO do DocLayNet, sem
treinar nada. Usado no experimento de split pra medir os dois modelos também
no val oficial (terreno neutro, sem vazamento pra nenhum dos dois).

  python scripts/eval_model.py \
      --model output/split_doc/model_final.pth \
      --json data/DocLayNet_core/COCO/val.json \
      --img-root data/DocLayNet_core/PNG \
      --output output/split_doc/eval_official
"""
import argparse
import json
import os

from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog, build_detection_test_loader
from detectron2.data.datasets import register_coco_instances
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.modeling import build_model

ZOO_CONFIG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
CLASSES = ["Caption", "Footnote", "Formula", "List-item", "Page-footer",
           "Page-header", "Picture", "Section-header", "Table", "Text", "Title"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="caminho do .pth")
    ap.add_argument("--json", required=True)
    ap.add_argument("--img-root", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    name = "eval_" + os.path.splitext(os.path.basename(args.json))[0]
    register_coco_instances(name, {}, args.json, args.img_root)
    MetadataCatalog.get(name).thing_classes = CLASSES

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(ZOO_CONFIG))
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(CLASSES)
    cfg.MODEL.WEIGHTS = args.model

    model = build_model(cfg)
    DetectionCheckpointer(model).load(args.model)
    model.eval()

    loader = build_detection_test_loader(cfg, name)
    evaluator = COCOEvaluator(name, tasks=("bbox",), output_dir=args.output)
    results = inference_on_dataset(model, loader, evaluator)

    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump({"model": args.model, "eval_json": args.json,
                   "bbox": results.get("bbox", {})}, f, indent=2)
    print(json.dumps(results.get("bbox", {}), indent=2))


if __name__ == "__main__":
    main()
