#!/bin/bash
#SBATCH --job-name=smoke
#SBATCH --partition=gpu-test
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --output=smoke-%j.out
#SBATCH --error=smoke-%j.err

apptainer run --nv ./pml.sif \
    python train.py \
    --outdir=training-runs \
    --data=datasets/cifar10.zip \
    --cfg=cifar \
    --cond=1 \
    --gpus=1 \
    --snap=10 \
    --kimg=10