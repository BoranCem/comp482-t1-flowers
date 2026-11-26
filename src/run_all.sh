#!/bin/bash
# Ana deney matrisi (3 seed). Her satir bagimsiz bir kosu; kesilirse --name ayni oldugu icin resume eder.
# Colab'da: !bash src/run_all.sh   (OUT=/content/drive/MyDrive/comp482 ortam degiskeniyle)
OUT=${OUT:-runs}
for SEED in 0 1 2; do
  python -m src.train --model small_cnn --mode scratch --aug standard --epochs 60 --seed $SEED --name small_cnn_scratch_s$SEED --out_dir $OUT
  for M in resnet50 deit_small; do
    python -m src.train --model $M --mode linear   --epochs 20 --seed $SEED --name ${M}_linear_s$SEED --out_dir $OUT
    python -m src.train --model $M --mode finetune --epochs 25 --seed $SEED --name ${M}_ft_s$SEED     --out_dir $OUT
  done
done
