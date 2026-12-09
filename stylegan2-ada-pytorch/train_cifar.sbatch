#!/bin/bash
#SBATCH --job-name=stylegan2_cifar
#SBATCH --partition=gpu-2h
#SBATCH --gpus-per-node=1
#SBATCH --constraint="80gb|40gb"
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

apptainer run --nv ./pml.sif \
    python train.py \
    --outdir=training-runs \
    --data=datasets/cifar10.zip \
    --cfg=cifar \
    --cond=1 \
    --gpus=1 \
    --snap=10