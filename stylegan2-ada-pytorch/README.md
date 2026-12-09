# StyleGAN2-ADA on CIFAR-10 — Hydra Cluster Reproduction Guide

This repository contains a complete setup for training **StyleGAN2-ADA** on **CIFAR-10** on the Hydra cluster (`hydra.ml.tu-berlin.de`). It is based on the original NVIDIA repository:

**https://github.com/NVlabs/stylegan2-ada-pytorch**

The repository already includes:
- `pml.def` — Apptainer definition (CUDA 11.0, Python 3.7.17, PyTorch 1.7.1)
- `train_cifar_full.sbatch` — SLURM batch script with auto-resume logic

Follow the steps below to build the container, prepare the dataset, train, and generate 50,000 CIFAR-10 images (5,000 per class).

---

## 0. Prerequisites

- SSH access to `username@hydra.ml.tu-berlin.de`.
- Permission to use the GPU teaching partitions: `gpu-teaching-2d`, `gpu-teaching-5h`, `gpu-teaching-7d` (students are restricted to these).
- A working directory on the cluster (your home directory is fine).

---

## 1. Clone the Repository

On the cluster head node (`hydra`):

```bash
cd ~
git clone https://github.com/NVlabs/stylegan2-ada-pytorch.git
cd stylegan2-ada-pytorch
```

## 2. Build the Apptainer Container
```bash
srun --partition=cpu-2h --pty bash
apptainer build -B /dev/shm:/tmp pml.sif pml.def
exit
```

## 3. Prepare the CIFAR-10 Dataset

StyleGAN2-ADA expects a ZIP archive in its own format. Use the repository tool.

1. Download the CIFAR-10 Python archive on a CPU node:
```bash
srun --partition=cpu-2h --pty bash
wget https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
```
2. Convert it inside the container:
```bash
apptainer exec pml.sif python3.7 dataset_tool.py \
    --source=cifar-10-python.tar.gz \
    --dest=datasets/cifar10.zip
exit
```

## 4. Train on CIFAR-10
The repository already contains train_cifar_full.sbatch. It:

- Requests an A100 80GB on gpu-teaching-2d (--gres=gpu:80gb:1)

- Uses the official CIFAR-10 configuration (--cfg=cifar --cond=1)

- Saves a snapshot every 10 ticks (--snap=10)

- Computes FID at every snapshot (--metrics=fid50k_full)

- Automatically resumes from the latest snapshot if one exists

Submit the job from the head node:

´´´bash
sbatch train_cifar_full.sbatch
squeue -u $USER
´´´

## 5. Monitor FID and Detect Collapse
Every ~3 minutes after training starts, the log contains a fid50k_full line:
```bash
grep fid50k_full sg2-<jobid>.out
```

If FID suddenly jumps up (e.g. from ~7 to 25, 100, 400), the model collapsed (generator outputs solid colors / noise). Stop it immediately:
```bash
scancel <jobid>

### 6. Generate 50,000 CIFAR-10 Images (5,000 per Class)
1. Pick the latest snapshot:
```bash
ls -lt training-runs/*/network-snapshot-*.pkl | head -n1
```
2. On a short GPU partition (e.g. gpu-teaching-9m or gpu-teaching-2h), run:
```bash
for c in 0 1 2 3 4 5 6 7 8 9; do
    apptainer exec --nv ./pml.sif python3.7 generate.py \
        --outdir=generated/class_${c} \
        --trunc=1.0 \
        --seeds=0-4999 \
        --network=training-runs/<run-dir>/network-snapshot-XXXXXX.pkl \
        --class=${c}
done
```
3. Check output:
```bash
du -sh generated
ls generated/class_0 | head
```




