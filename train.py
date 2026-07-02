import gc
import warnings
import hydra
from omegaconf import DictConfig
import os
import sys

# Add project root to system path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import main

# Ignore warnings
warnings.filterwarnings("ignore")


@hydra.main(config_path="config", config_name="config", version_base=None)
def train_main(cfg: DictConfig):
    """
    Training entry function, sets mode to train and calls main function.

    Uses Hydra for configuration management. All parameters use key=value format:

    Examples:
        python train.py model=cyclegan data=PD_data task_name=PD
        python train.py model=multimodal_cyclegan_ams data=PD_data task_name=PD
        accelerate launch train.py model=cyclegan data=PD_data mixed_precision=fp16

    Args:
        cfg: Hydra configuration object
    """
    # Set mode to train
    cfg.mode = 'train'

    # Call main function
    main(cfg)


if __name__ == "__main__":
    # Clean up memory
    gc.collect()

    # Run training function
    train_main()
