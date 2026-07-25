#!/bin/bash
# Fila de treinos da madrugada. Roda uma instância por GPU, em dois terminais:
#
#   nohup ./scripts/run_queue.sh 0 > output/queue_gpu0.log 2>&1 &
#   nohup ./scripts/run_queue.sh 1 > output/queue_gpu1.log 2>&1 &
#
# Cada treino leva ~4h (15k iters, avaliação só no final). 4 por GPU ~ 16h.
# Se um treino cair, a fila segue pro próximo; o que já terminou não repete
# (marca com o arquivo "done" dentro do output).
set -u
cd "$(dirname "$0")/.."
GPU=$1
PY=.venv/bin/python
export SETUPTOOLS_USE_DISTUTILS=stdlib
export CUDA_VISIBLE_DEVICES=$GPU

train () {  # train <nome> <familia-aug> <seed>
  local name=$1 aug=$2 seed=$3
  local out=output/$name
  if [ -f "$out/done" ]; then echo "[fila] $name ja feito, pulando"; return; fi
  echo "[fila] $(date '+%d/%m %H:%M') comecando $name (aug=$aug seed=$seed gpu=$GPU)"
  $PY scripts/train_baseline.py \
      --train-json data/subsets/train_10pct_seed42.json \
      --val-json data/DocLayNet_core/COCO/val.json \
      --img-root data/DocLayNet_core/PNG \
      --output-dir "$out" --aug "$aug" --seed "$seed" \
      --ims-per-batch 16 --base-lr 0.02 --max-iter 15000 \
      --steps 10000 13500 --warmup 1000 \
      --eval-period 0 --checkpoint-period 999999 \
      && touch "$out/done" \
      || echo "[fila] FALHOU: $name (ver $out/log.txt)"
}

# baseline e "all" primeiro: se algo der errado no meio da noite,
# a comparacao principal ja existe
if [ "$GPU" = "0" ]; then
  train abl_none_s42  none        42
  train abl_none_s44  none        44
  train abl_geo_s42   geometric   42
  train abl_conv_s42  conv        42
else
  train abl_none_s43  none        43
  train abl_all_s42   all         42
  train abl_all_s43   all         43
  train abl_photo_s42 photometric 42
fi
echo "[fila] GPU $GPU terminou: $(date '+%d/%m %H:%M')"
