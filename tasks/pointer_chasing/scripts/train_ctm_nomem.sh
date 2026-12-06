#!/bin/bash
# Usage (from the repository root): RUN=1 bash tasks/pointer_chasing/scripts/train_ctm_nomem.sh
# DEVICE=-1 uses MPS when available, otherwise the CPU.
RUN=${RUN:-1}
DEVICE=${DEVICE:-0}
VARIANT="nomem"
LOG_DIR="logs/pointer_chasing/${VARIANT}/run${RUN}/ctm_16_8"
SEED=$((RUN - 1))

python -m tasks.pointer_chasing.train \
    --variant $VARIANT \
    --log_dir $LOG_DIR \
    --seed $SEED \
    --data_seed 0 \
    --n_notes 8 \
    --twin \
    --max_distractor_len 3 \
    --train_hops 1 2 3 \
    --test_hops 1 2 3 4 5 6 \
    --train_per_hop 66667 \
    --test_per_hop 2000 \
    --iterations 16 \
    --memory_length 8 \
    --d_model 256 \
    --d_input 256 \
    --n_synch_out 256 \
    --n_synch_action 256 \
    --synapse_depth 1 \
    --heads 4 \
    --memory_hidden_dims 32 \
    --dropout 0.0 \
    --deep_memory \
    --no-do_normalisation \
    --neuron_select_type "random-pairing" \
    --batch_size 128 \
    --batch_size_test 500 \
    --lr 0.0001 \
    --training_iterations 40001 \
    --warmup_steps 500 \
    --use_scheduler \
    --scheduler_type "cosine" \
    --weight_decay 0.0 \
    --gradient_clipping -1 \
    --track_every 1000 \
    --save_every 5000 \
    --device $DEVICE \
    --no-use_amp
