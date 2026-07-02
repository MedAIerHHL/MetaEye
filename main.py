import gc
import os
import warnings
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
import logging

from trainer import create_trainer
from utils.tools import setup_seed, get_git_revision_hash, get_git_revision_short_hash
from utils.accelerator import (
    setup_accelerator,
    is_main_process,
    AcceleratorManager
)


@hydra.main(config_path="config", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """
    Main function: creates and runs the trainer for training.

    Args:
        cfg: Hydra configuration object
    """

    # Set random seed
    if hasattr(cfg, 'manual_seed'):
        setup_seed(cfg.manual_seed)

    # Get working directory
    orig_cwd = hydra.utils.get_original_cwd()

    # Create experiment directory
    if cfg.exp_name.startswith('/'):
        exp_dir = HydraConfig.get().runtime.output_dir
        logging.info(f"Using absolute path for exp_dir: {exp_dir}")
    else:
        exp_dir = os.path.join(orig_cwd, cfg.save_result_dir, cfg.exp_name)

    os.makedirs(exp_dir, exist_ok=True)

    # Create checkpoint and log directories
    checkpoint_dir = os.path.join(exp_dir, "checkpoints")
    tensorboard_dir = os.path.join(exp_dir, "tensorboard")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(tensorboard_dir, exist_ok=True)

    logger = logging.getLogger(__name__)

    # Initialize Accelerator
    mixed_precision = getattr(cfg, 'mixed_precision', 'no')
    gradient_accumulation_steps = getattr(cfg.trainer, 'gradient_accumulation_steps', 1) if hasattr(cfg, 'trainer') else 1

    accelerator = setup_accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        project_dir=exp_dir,
        seed=getattr(cfg, 'manual_seed', None)
    )

    # Git version information
    if is_main_process():
        logger.info("Git Version Info:" + get_git_revision_short_hash())

    # Log experiment info
    if is_main_process():
        logger.info(f"Starting experiment: {(cfg.mode).upper()} {cfg.model.name} for {cfg.task_name} in {cfg.exp_name}")
        logger.info(f"Using Accelerate: device={accelerator.device}, num_processes={accelerator.num_processes}, mixed_precision={mixed_precision}")

    if is_main_process():
        logger.info(f"exp_dir: {exp_dir}")
        logger.info(f"checkpoint_dir: {checkpoint_dir}")
        logger.info(f"tensorboard_dir: {tensorboard_dir}")

    try:
        # Create trainer
        trainer = create_trainer(cfg, exp_dir, checkpoint_dir, tensorboard_dir)

        # Set up model and data loaders
        trainer.setup_model()
        trainer.setup_dataloaders()

        # Determine whether to resume training
        checkpoint_path = None
        if hasattr(cfg.model, 'resume_checkpoint') and cfg.model.resume_checkpoint:
            checkpoint_path = find_checkpoint(cfg.model.resume_checkpoint, orig_cwd)
            if checkpoint_path:
                logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
                resume_state = trainer.load_checkpoint(checkpoint_path)
                trainer.train(resume_state)
            else:
                logger.info("No checkpoint found or specified, starting training from scratch")
                trainer.train()
        else:
            # Start training from scratch
            trainer.train()

        logger.info(f"Completing for experiment: {cfg.exp_name} in mode: {cfg.mode} for {cfg.task_name}")
        logger.info(f"exp_dir: {exp_dir}")
        logger.info(f"checkpoint_dir: {checkpoint_dir}")
        logger.info(f"tensorboard_dir: {tensorboard_dir}")

    except Exception as e:
        if is_main_process():
            logger.error(f"Error occurred: {str(e)}", exc_info=True)
            logger.info(f"exp_dir: {exp_dir}")
        raise


def find_checkpoint(checkpoint_path, orig_cwd):
    """
    Find checkpoint file

    Args:
        checkpoint_path: Checkpoint path specified in config
        orig_cwd: Original working directory

    Returns:
        str: Full path to found checkpoint, or None if not found
    """
    logger = logging.getLogger(__name__)

    # If full path is specified, use directly
    if os.path.isfile(checkpoint_path):
        return checkpoint_path

    # Check path relative to original working directory
    abs_path = os.path.join(orig_cwd, checkpoint_path)
    if os.path.isfile(abs_path):
        return abs_path

    # If directory, find the latest checkpoint
    if os.path.isdir(checkpoint_path):
        checkpoint_dir = checkpoint_path
    elif os.path.isdir(abs_path):
        checkpoint_dir = abs_path
    else:
        logger.warning(f"Checkpoint path not found: {checkpoint_path}")
        return None

    # Find all checkpoints in directory
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pth')]
    if not checkpoints:
        logger.warning(f"No checkpoint files found in {checkpoint_dir}")
        return None

    # Priority: best.pth > latest.pth > by iteration/epoch > by modified time
    if 'best.pth' in checkpoints:
        checkpoint_path = os.path.join(checkpoint_dir, 'best.pth')
        logger.info(f"Found best checkpoint: {checkpoint_path}")
        return checkpoint_path

    if 'latest.pth' in checkpoints:
        checkpoint_path = os.path.join(checkpoint_dir, 'latest.pth')
        logger.info(f"Found latest checkpoint: {checkpoint_path}")
        return checkpoint_path

    iter_checkpoints = [f for f in checkpoints if f.startswith('iter_')]
    epoch_checkpoints = [f for f in checkpoints if f.startswith('epoch_')]

    if iter_checkpoints:
        iter_checkpoints.sort(key=lambda x: int(x.split('_')[1].split('.')[0]), reverse=True)
        checkpoint_path = os.path.join(checkpoint_dir, iter_checkpoints[0])
        logger.info(f"Found latest iter checkpoint: {checkpoint_path}")
        return checkpoint_path

    if epoch_checkpoints:
        epoch_checkpoints.sort(key=lambda x: int(x.split('_')[1].split('.')[0]), reverse=True)
        checkpoint_path = os.path.join(checkpoint_dir, epoch_checkpoints[0])
        logger.info(f"Found latest epoch checkpoint: {checkpoint_path}")
        return checkpoint_path

    checkpoints.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoint_dir, x)), reverse=True)
    checkpoint_path = os.path.join(checkpoint_dir, checkpoints[0])
    logger.info(f"Found checkpoint (by modified time): {checkpoint_path}")
    return checkpoint_path


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    gc.collect()
    main()
