#!/usr/bin/env bash

set -e
cd "$(dirname "$0")/.."

PERCENTS="156 469 781 1563"
ROUNDS=5
warmup_step=0.10

for percent in $PERCENTS; do
  python main.py \
      --model          dta-gt \
      --dataset        nasbench201 \
      --percent        "$percent" \
      --warmup_step    "$warmup_step" \
      --graph_readout  att \
      --lambda_rank    0.2 \
      --rounds         "$ROUNDS" \
      --device         cuda \
      --epochs         3000 \
      --patience       100 \
      --selection_metric tau \
      --pe_k           4 \
      --use_aux_loss   1 \
      --predict_target accuracy
done
