"""
"""

import pandas as pd
from PIL.Image import Image
from functools import lru_cache 

# unsued
import torch 
import lightning


@lru_cache(maxsize=5)
def load_checkpoint(path: str) -> lightning.LightningModule:
    """
    path: path to checkpoint file
    returns: initialized model
    """
    return None # TODO


def benchmark_loss(run: str) -> pd.DataFrame:
    """
    run: path to directory containing model checkpoints. 

    returns: DataFrame with columns (checkpoint_path, testing loss, training loss)
    """
    # TODO
    return pd.DataFrame()


def benchmark_fid(run: str) -> pd.DataFrame:
    """
    run: path to directory containing model checkpoints. 

    returns: DataFrame with columns (checkpoint_path, FID)
    """
    # TODO
    return pd.DataFrame()


def image_trajectory(run: str) -> list[Image]: # TODO: better image type?
    """
    run: path to directory containing model checkpoints. 

    returns: list of images sampled across checkpoints from the same noise.
    """
    # TODO
    return []


if __name__ == '__main__':
    import sys

    runs = sys.argv[1:]
    
    for run in runs:
        print(f"evaluating '{run}'")
        # TODO check if run is a valid dir
        # TODO make available gpus are utilized
        df_fid = benchmark_fid(run)
        df_loss = benchmark_loss(run)
        df = None # TODO merge fid and loss df's
        trajectories = [image_trajectory(run) for _ in range(5)]
        # TODO save df's and trajectories into run dir.

