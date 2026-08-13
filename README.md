# DocLayNet em 10%: baseline + ablação de data augmentation

Material suplementar do artigo da disciplina MAC5768 (IME-USP). Reproduzimos o
baseline Mask R-CNN R50 do paper do DocLayNet (KDD'22) usando 10% do dataset e
medimos o efeito de três famílias de data augmentation pensadas para documento
escaneado: geométrica (afim leve com fundo branco), fotométrica (brilho,
contraste, gamma, ruído) e filtros por convolução (blur, sharpen,
erosão/dilatação).

[Read the paper](https://github.com/guilhermefelipetto/doclaynet-augmentation-study/blob/main/paper.pdf)

## O que é cada arquivo

- `env/SETUP.md`: como montar o ambiente (Detectron2 0.6, torch 1.10, CUDA 11.3)
- `scripts/inspect_coco.py`: estatísticas dos jsons COCO do DocLayNet
- `scripts/sample_fraction.py`: amostra os 10% por documento inteiro,
  estratificado por tipo de documento, seed fixa
- `scripts/augmentations.py`: as três famílias de augmentation
- `scripts/preview_aug.py`: salva imagens com as caixas pra conferir as
  augmentations no olho
- `scripts/train_baseline.py`: o treino em si (registra dataset, treina,
  avalia, grava hiperparâmetros + seed em `run_manifest.json`)
- `scripts/run_queue.sh`: fila de treinos da ablação (uma instância por GPU)
- `scripts/collect_results.py`: junta os mAPs das rodadas numa tabela
- `scripts/make_leakage_splits.py`: gera os splits do experimento de
  vazamento (por documento vs por página, mesmo tamanho)
- `scripts/run_queue_split.sh`: fila do experimento de vazamento
- `scripts/eval_model.py`: avalia um modelo já treinado em qualquer json
- `scripts/make_figures.py` e `scripts/plot_learning_curve.py`: figuras
- `data/subsets/*.manifest.json`: proveniência das amostras (documentos
  escolhidos, seed, distribuição de classes, vazamento por braço)
- `results/`: tabelas (ablation.csv, split_leakage.csv) e figuras
- `paper/`: fonte LaTeX do artigo (main.tex + refs.bib + figs/)

## Como reproduzir

1. Ambiente: seguir `env/SETUP.md`.
2. Baixar o DocLayNet core (~28 GB) e extrair em `data/DocLayNet_core/`:
   <https://developer.ibm.com/exchanges/data/all/doclaynet/>
3. Gerar o subset de treino (determinístico, seed 42):
   ```bash
   .venv/bin/python scripts/sample_fraction.py \
       --coco data/DocLayNet_core/COCO/train.json \
       --fraction 0.10 --seed 42 --out data/subsets/train_10pct_seed42
   ```
4. Rodar a fila da ablação (8 treinos, ~16 h em 2× RTX 3090 Ti):
   ```bash
   nohup ./scripts/run_queue.sh 0 > output/queue_gpu0.log 2>&1 &
   nohup ./scripts/run_queue.sh 1 > output/queue_gpu1.log 2>&1 &
   ```
5. Coletar: `.venv/bin/python scripts/collect_results.py`

A avaliação é sempre no val completo (6.489 páginas), métrica mAP@0.5:0.95
(bbox), a mesma do paper. Cada rodada grava sua config resolvida e seed no
próprio diretório de output.
