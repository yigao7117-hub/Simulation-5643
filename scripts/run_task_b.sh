#!/bin/bash
# Task B (place red on blue) pipeline: wait for training, select a checkpoint, evaluate C0-C5 twice, pool.
# Checkpoint selection uses seeds 2000-2009 (C0), which do not overlap the evaluation seeds 1000-1049.
# Usage: scripts/run_task_b.sh <training run dir, e.g. checkpoints/bc_rnn_image/<task>/bc_rnn_image_franka_place_red/<time>>
#        [training pid to wait for]
set -u
cd "$(dirname "$0")/.."
mkdir -p logs/task_b
TRAIN_DIR=$1; PID=${2:-}
HORIZON=335  # same horizon / demo-length ratio as Task A (800 / 239 steps -> 335 / 100 steps)
EVAL="--task_variant place_red --horizon $HORIZON"
[ -n "$PID" ] && while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "$(date '+%F %T') training finished" >> logs/task_b_driver.log

best=""; best_k=-1
for e in 200 300 400 500; do
  ck=$TRAIN_DIR/models/model_epoch_$e.pth
  [ -f "$ck" ] || continue
  scripts/run_eval_resilient.sh logs/task_b_ckpt_e$e.log --condition C0 --checkpoint "$ck" --num_episodes 10 \
      --seed_base 2000 --run_name task_b/checkpoint_selection/epoch_$e --no_video $EVAL
  k=$(awk -F, 'NR==1{for(i=1;i<=NF;i++)if($i=="success")s=i} NR>1{t+=$s}END{print t+0}' \
      results/task_b/checkpoint_selection/epoch_$e/eval_C0/episodes.csv)
  echo "$(date '+%F %T') epoch $e: $k/10" >> logs/task_b_driver.log
  if [ "$k" -ge "$best_k" ]; then best_k=$k; best=$ck; fi  # ties -> later epoch
done
echo "$(date '+%F %T') selected $best ($best_k/10)" >> logs/task_b_driver.log

for run in run1 run2; do
  scripts/run_all.sh "$best" task_b/$run 50 "C0 C1 C2 C3 C4 C5" "$EVAL"
  echo "$(date '+%F %T') $run done" >> logs/task_b_driver.log
done
source ~/isaac/activate.sh
python scripts/combine_runs.py results/task_b/combined results/task_b/run1 results/task_b/run2 > logs/task_b_combine.log 2>&1
echo "$(date '+%F %T') ALL_DONE" >> logs/task_b_driver.log
