#!/bin/bash
# Fila do experimento de split (vazamento doc vs página). Um braço por GPU:
#
#   nohup ./scripts/run_queue_split.sh 0 > output/queue_split_gpu0.log 2>&1 &
#   nohup ./scripts/run_queue_split.sh 1 > output/queue_split_gpu1.log 2>&1 &
#
# GPU 0 treina o braço doc, GPU 1 o braço page. Config idêntica à da ablação
# (sem augmentation). Cada braço: treino ~4h + avaliação no val interno + uma
# segunda avaliação no val oficial completo (terreno neutro).
set -u
cd "$(dirname "$0")/.."
GPU=$1
PY=.venv/bin/python
export SETUPTOOLS_USE_DISTUTILS=stdlib
export CUDA_VISIBLE_DEVICES=$GPU

if [ "$GPU" = "0" ]; then ARM=doc; else ARM=page; fi
OUT=output/split_$ARM

if [ -f "$OUT/done" ]; then
  echo "[fila] split_$ARM ja feito"
  exit 0
fi

echo "[fila] $(date '+%d/%m %H:%M') comecando split_$ARM (gpu=$GPU)"
$PY scripts/train_baseline.py \
    --train-json data/subsets/split_${ARM}_train.json \
    --val-json data/subsets/split_${ARM}_val.json \
    --img-root data/DocLayNet_core/PNG \
    --output-dir "$OUT" --aug none --seed 42 \
  && $PY scripts/eval_model.py \
    --model "$OUT/model_final.pth" \
    --json data/DocLayNet_core/COCO/val.json \
    --img-root data/DocLayNet_core/PNG \
    --output "$OUT/eval_official" \
  && touch "$OUT/done" \
  || echo "[fila] FALHOU: split_$ARM (ver $OUT/log.txt)"
echo "[fila] GPU $GPU terminou: $(date '+%d/%m %H:%M')"
