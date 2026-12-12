"""
"""

import pandas as pd
from pathlib import Path

# unsued
import torch 
from lightning import LightningModule


def benchmark_train_loss(model: LightningModule) -> float:
    """
    model: initialized from checkpoint

    returns: DataFrame with columns (checkpoint_path, testing loss, training loss)
    """
    # TODO
    return 0

def benchmark_val_loss(model: LightningModule) -> float:
    """
    model: initialized from checkpoint

    returns: DataFrame with columns (checkpoint_path, testing loss, training loss)
    """
    # TODO
    return 0


def benchmark_fid(model: LightningModule) -> float:
    """
    model: initialized from checkpoint

    returns: DataFrame with columns (checkpoint_path, FID)
    """
    # TODO
    return 0



if __name__ == '__main__':
    import sys

    runs = [Path(p) for p in sys.argv[1:]]

    noise = torch.randn()
    
    for run in runs:
        print(f"evaluating '{run}'")

        df = pd.DataFrame()
        trajectories = []

        for checkpoint in run.glob('*.chkpt'):
            model = None # TODO
            fid = benchmark_fid(model)
            loss_val = benchmark_val_loss(model)
            loss_train = benchmark_train_loss(model)
            images = model(noise)

        
        # TODO save fid's, loss's and image trajectories

