import os
import logging
from typing import Dict, Type, Callable
import importlib
from pathlib import Path

# Trainer registry
TRAINERS = {}

def register_trainer(name: str) -> Callable:
    """
    Trainer registration decorator

    Args:
        name: Trainer name

    Returns:
        Decorator function
    """
    def register_trainer_cls(cls):
        if name in TRAINERS:
            if TRAINERS[name].__name__ == cls.__name__:
                return cls
            logging.warning(f"Duplicate registration of trainer '{name}'")
        TRAINERS[name] = cls
        return cls
    return register_trainer_cls

def get_trainer(name: str):
    """
    Get trainer class by name

    Args:
        name: Trainer name

    Returns:
        Trainer class
    """
    if name not in TRAINERS:
        _auto_import_trainers()

    if name not in TRAINERS:
        raise KeyError(f"Unknown trainer type: '{name}'. Available types: {list(TRAINERS.keys())}")
    return TRAINERS[name]

def create_trainer(cfg, exp_dir=None, checkpoint_dir=None, tensorboard_dir=None):
    """
    Create trainer instance

    Args:
        cfg: Configuration object
        exp_dir: Experiment directory
        checkpoint_dir: Checkpoint directory
        tensorboard_dir: TensorBoard directory

    Returns:
        Trainer instance
    """
    trainer_type = cfg.trainer.type if hasattr(cfg, 'trainer') and hasattr(cfg.trainer, 'type') else 'base'

    if trainer_type not in TRAINERS:
        _auto_import_trainers()

    trainer_cls = get_trainer(trainer_type)

    if exp_dir is None:
        exp_dir = os.path.join(cfg.save_result_dir, cfg.exp_name)
        os.makedirs(exp_dir, exist_ok=True)

    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(exp_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

    if tensorboard_dir is None:
        tensorboard_dir = os.path.join(exp_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)

    return trainer_cls(cfg, exp_dir, checkpoint_dir, tensorboard_dir)

def _auto_import_trainers() -> None:
    """
    Auto-import all trainer definition modules in the trainer directory
    """
    base_dir = Path(__file__).parent
    for item in os.listdir(base_dir):
        module_path = base_dir / item

        if module_path.is_file() and module_path.suffix == '.py' and module_path.name != '__init__.py':
            module_name = f"{__package__}.{module_path.stem}"
            try:
                importlib.import_module(module_name)
                logging.debug(f"Imported trainer module: {module_name}")
            except ImportError as e:
                logging.warning(f"Failed to import {module_name}: {e}")

# Auto-load trainers on import
_auto_import_trainers()
