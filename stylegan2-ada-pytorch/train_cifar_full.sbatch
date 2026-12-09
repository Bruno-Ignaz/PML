#!/bin/bash
#SBATCH --job-name=sg2_cifar
#SBATCH --partition=gpu-teaching-2d
#SBATCH --gres=gpu:80gb:1
#SBATCH --constraint="80gb|3090"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=sg2-%j.out
#SBATCH --error=sg2-%j.err
#SBATCH --time=47:59:00
#SBATCH --requeue

RUN_DIR=training-runs
LATEST=$(ls -t ${RUN_DIR}/*/network-snapshot-*.pkl 2>/dev/null | head -n1)

if [ -n "$LATEST" ]; then
    echo "Resuming from $LATEST"
    RESUME_ARG="--resume=$LATEST"
else
    echo "Starting fresh"
    RESUME_ARG=""
fi

apptainer exec --nv ./pml.sif \
    python3.7 train.py \
    --outdir=${RUN_DIR} \
    --data=datasets/cifar10.zip \
    --cfg=cifar \
    --cond=1 \
    --gpus=1 \
    --snap=10 \
    --metrics=fid50k_full \
    $RESUME_ARG