#!/usr/bin/env bash

set -e
cd "$(dirname "$0")/.."

PERCENTS="100 172 424 4236"
ROUNDS=5
warmup_step=0.10

for percent in $PERCENTS; do
  python main.py \
      --model          dta-gt \
      --dataset        nasbench101 \
      --percent        "$percent" \
      --warmup_step    "$warmup_step" \
      --d_model        180 \
      --gcn_layers     10 \
      --graph_n_head   6 \
      --graph_readout  att \
      --lambda_mse     1.0 \
      --lambda_rank    0.2 \
      --lambda_consistency 0.0 \
      --rounds         "$ROUNDS" \
      --device         cuda \
      --epochs         3000 \
      --patience       100 \
      --selection_metric tau \
      --pe_k           4 \
      --use_aux_loss   1 \
      --predict_target accuracy
done
