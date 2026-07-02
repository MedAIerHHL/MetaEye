from abc import abstractmethod
import math
import os
import time
import logging
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Optional, Union, Any
import shutil

import torch
from torch.utils.tensorboard import SummaryWriter
from omegaconf import DictConfig, OmegaConf
from models import get_model
from trainer import register_trainer
from utils.tools import print_model_info, setup_seed, GPU_info
from utils.accelerator import (
    AcceleratorManager,
    is_main_process,
    setup_accelerator,
)
from data import get_dataloader


@register_trainer('base')
class BaseTrainer:
    """
    Base trainer class defining the common training workflow.
    This class should be inherited, not used directly.
    """

    def __init__(self,
                 cfg: DictConfig,
                 exp_dir: str,
                 checkpoint_dir: str,
                 tensorboard_dir: str):
        """
        Initialize the trainer

        Args:
            cfg: Hydra configuration object
            exp_dir: Experiment directory
            checkpoint_dir: Checkpoint directory
            tensorboard_dir: TensorBoard directory
        """
        self.cfg = cfg
        self.exp_dir = exp_dir
        self.checkpoint_dir = checkpoint_dir
        self.tensorboard_dir = tensorboard_dir

        # Set up logging
        self.setup_logging()

        # Set up device
        self.setup_device()

        # Initialize model and datasets in subclasses
        self.model = None

        # Training state
        self.start_iter = 0
        self.current_iter = 0
        self.current_epoch = 0

        # TensorBoard writer
        if is_main_process():
            self.writer = SummaryWriter(tensorboard_dir)

    def setup_logging(self):
        self.logger = logging.getLogger(__name__)

    def setup_device(self):
        """
        Set up device using Hugging Face Accelerate

        Accelerate handles:
        - Distributed training initialization and device assignment
        - Mixed precision training
        - Gradient accumulation
        """
        # Get AcceleratorManager instance
        self.accelerator_manager = AcceleratorManager.get_instance()

        # Get mixed precision config
        mixed_precision = getattr(self.cfg, 'mixed_precision', 'no')
        gradient_accumulation_steps = getattr(self.cfg.trainer, 'gradient_accumulation_steps', 1)

        # Initialize Accelerator if not already initialized
        if not self.accelerator_manager.is_initialized:
            self.accelerator = setup_accelerator(
                mixed_precision=mixed_precision,
                gradient_accumulation_steps=gradient_accumulation_steps,
                project_dir=self.exp_dir,
            )
        else:
            self.accelerator = self.accelerator_manager.accelerator

        # Set device info
        self.device = self.accelerator.device
        self.rank = self.accelerator.process_index
        self.local_rank = self.accelerator.local_process_index
        self.world_size = self.accelerator.num_processes
        self.distributed = self.world_size > 1
        self.multi_gpu = self.distributed

        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"Distributed training: {self.distributed} (world_size: {self.world_size})")

        if self.distributed:
            self.logger.info(f"Process rank: {self.rank}, local_rank: {self.local_rank}")

        GPU_info(self.device)

    def setup_model(self):
        """Initialize model"""
        # Check if using AMS version
        self.use_ams = 'ams' in self.cfg.model.name

        # Determine model type
        model_type = self.cfg.model.name
        if self.use_ams:
            model_type = f"{model_type}".replace('_ams', '')
            self.logger.info(f"Using AMS version of {model_type.upper()} model")
        else:
            self.logger.info(f"Using {model_type.upper()} model")

        # Initialize model
        self.model = get_model(model_type, cfg=self.cfg)
        self.model.setup(device=self.device, accelerator=self.accelerator)

        # Print model information
        print_model_info(self.model, self.logger)

    def setup_dataloaders(self):
        """
        Set up training data loaders.

        Uses Accelerate for distributed DataLoader preparation.
        """
        is_distributed = self.accelerator.num_processes > 1
        self.logger.info(f"Distributed mode: {is_distributed}, num_processes: {self.accelerator.num_processes}")

        self.logger.info("Setting up training dataloaders...")

        # Create training dataloader
        self.train_dataset, self.train_loader = get_dataloader(
            self.cfg,
            mode='train',
            batch_size=self.cfg.data.train.batch_size,
            num_workers=self.cfg.data.train.num_workers,
            distributed=is_distributed
        )

        # Prepare with accelerator (auto-adds DistributedSampler if needed)
        self.train_loader = self.accelerator.prepare(self.train_loader)
        self.logger.info(f"Train loader prepared. Sampler type: {type(self.train_loader.sampler).__name__ if hasattr(self.train_loader, 'sampler') else 'N/A'}")

        # Log dataset size
        if is_main_process():
            self.logger.info(f"Training dataset size: {len(self.train_dataset)}")

    def train(self, resume_state=None):
        """Train the model

        Args:
            resume_state: Optional dictionary containing resume state information
        """
        self.logger.info("Starting training...")

        # If resume state provided, restore training state
        if resume_state is not None:
            if 'epoch' in resume_state:
                self.current_epoch = resume_state['epoch']
            if 'iteration' in resume_state:
                self.current_iter = resume_state['iteration']
            self.logger.info(f"Resuming from epoch {self.current_epoch}, iteration {self.current_iter}")

        # Determine training mode: epoch-based or iteration-based
        max_epoch = self.cfg.trainer.get('max_epoch', 0) if hasattr(self.cfg, 'trainer') else 0
        max_iter = self.cfg.trainer.get('max_iter', 0) if hasattr(self.cfg, 'trainer') else 0

        self.use_max_epoch = False
        self.use_max_iter = False

        if max_epoch is not None and max_epoch > 0:
            self.use_max_epoch = True
            if max_iter is not None and max_iter > 0:
                self.logger.warning(f"Both max_epoch={max_epoch} and max_iter={max_iter} are set. Using max_epoch.")
        elif max_iter is not None and max_iter > 0:
            self.use_max_iter = True
        else:
            self.logger.warning("Neither max_epoch nor max_iter is set. Using default max_iter=10000.")
            if not hasattr(self.cfg, 'trainer'):
                self.cfg.trainer = OmegaConf.create()
            self.cfg.trainer.max_iter = 10000
            self.use_max_iter = True

        try:
            # Epoch-based training
            if self.use_max_epoch:
                start_epoch = self.current_epoch if self.current_epoch > 0 else 0

                for epoch in tqdm(range(start_epoch, self.cfg.trainer.max_epoch), desc="Training Epochs"):
                    self.current_epoch = epoch + 1

                    # Set sampler epoch for distributed training (ensures different shuffle per epoch)
                    if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
                        self.train_loader.sampler.set_epoch(self.current_epoch)

                    epoch_losses = self.train_epoch(epoch=self.current_epoch, iteration=self.current_iter)

                    # Save checkpoint at fixed frequency
                    save_freq_epoch = getattr(self.cfg.trainer, 'save_freq_epoch')
                    if (((self.current_epoch % save_freq_epoch == 0)
                         or self.current_epoch % 500 == 0
                         or (self.current_epoch == self.cfg.trainer.max_epoch - 1))
                         and is_main_process()):
                        self.save_checkpoint(epoch=self.current_epoch, name=self.cfg.model.name)

                    # Check if max_iter is also reached
                    if self.use_max_iter and self.current_iter >= self.cfg.trainer.max_iter:
                        self.logger.info(f"Reached maximum iterations ({self.cfg.trainer.max_iter})")
                        break

            # Iteration-based training
            else:
                for _ in tqdm(range(self.current_iter, self.cfg.trainer.max_iter), desc="Training Iterations"):
                    losses = self.train_iter()

                    # Save checkpoint at fixed iteration frequency
                    save_freq_iter = getattr(self.cfg.trainer, 'save_freq_iter')
                    if self.current_iter % save_freq_iter == 0 and self.current_iter > 0 and is_main_process():
                        self.save_checkpoint(epoch=self.current_epoch, name=self.cfg.model.name)

            # Final save
            if is_main_process():
                self.save_checkpoint(epoch=self.current_iter, name=self.cfg.model.name)

        except KeyboardInterrupt:
            self.logger.info(f"Training interrupted for experiment: {self.cfg.exp_name} in mode: {self.cfg.mode} for {self.cfg.task_name} by user")
            self.logger.info(f"exp_dir: {self.exp_dir}")
            self.logger.info(f"checkpoint_dir: {self.checkpoint_dir}")
            self.logger.info(f"tensorboard_dir: {self.tensorboard_dir}")
            if is_main_process():
                self.save_checkpoint(epoch=self.current_iter, name=f'{self.cfg.model.name}_interrupted')
        finally:
            # Clean up
            if hasattr(self, 'writer') and is_main_process():
                self.writer.close()

    def train_epoch(self, epoch=None, iteration=None):
        """Train for one epoch"""
        self.model.train()

        if not hasattr(self, 'train_loader'):
            self.logger.error("No train_loader found.")
            return {}

        log_freq_iter = getattr(self.cfg.trainer, 'log_freq_iter')

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch}/{self.cfg.trainer.max_epoch}", disable=not is_main_process())
        epoch_losses = {}

        for batch_idx, data in enumerate(progress_bar):
            # Update iteration counter
            self.current_iter += 1

            # Process one batch
            losses, display_losses = self.train_step(
                data,
                epoch=self.current_epoch,
                iteration=self.current_iter,
            )

            # Accumulate losses
            for k, v in losses.items():
                if isinstance(v, (int, float)):
                    if k not in epoch_losses:
                        epoch_losses[k] = []
                    epoch_losses[k].append(v)

            # Update progress bar
            if is_main_process():
                progress_bar.set_postfix_str(" | ".join([f"{k}: {v:.4f}" for k, v in display_losses.items()]))

            # Log losses by iteration frequency
            if log_freq_iter is not None and self.current_iter % log_freq_iter == 0 and is_main_process() and self.current_iter > 0:
                batch_desc = f"Epoch {self.current_epoch} Iter {batch_idx + 1}/{len(self.train_loader)} (Global Iteration: {self.current_iter}) | "
                batch_desc += " | ".join([f"{k}: {v:.4f}" for k, v in losses.items()])
                self.logger.info(batch_desc)
                self.log_losses(losses, self.current_iter, log_by='iter', prefix='Train')

            # Save checkpoint at iteration frequency (during epoch training)
            save_freq_iter = getattr(self.cfg.trainer, 'save_freq_iter')
            if save_freq_iter and self.current_iter % save_freq_iter == 0 and self.current_iter > 0 and is_main_process():
                self.save_checkpoint(epoch=self.current_epoch, name=self.cfg.model.name)

            # Check if max_iter reached
            if hasattr(self.cfg.trainer, 'max_iter') and self.cfg.trainer.max_iter is not None and self.current_iter >= self.cfg.trainer.max_iter:
                self.logger.info(f"Reached max iterations ({self.cfg.trainer.max_iter})")
                break

        # Calculate average losses for the epoch
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}

        # Log epoch losses
        if is_main_process():
            self.log_losses(avg_losses, self.current_epoch, log_by='epoch')
            self.logger.info(f"Epoch {self.current_epoch} | " + " | ".join([f"{k}: {v:.4f}" for k, v in avg_losses.items()]))
        return avg_losses

    def train_iter(self):
        """Train for one iteration"""
        if not hasattr(self, 'train_iter_loader'):
            if not hasattr(self, 'train_loader'):
                self.logger.error("No train_loader found.")
                return {}
            self.train_iter_loader = iter(self.train_loader)
            self._iter_epoch_count = 0

        try:
            data = next(self.train_iter_loader)
        except StopIteration:
            # DataLoader exhausted, restart
            self._iter_epoch_count += 1
            if hasattr(self.train_loader, 'sampler') and hasattr(self.train_loader.sampler, 'set_epoch'):
                self.train_loader.sampler.set_epoch(self._iter_epoch_count)
            self.train_iter_loader = iter(self.train_loader)
            data = next(self.train_iter_loader)

        # Process one batch
        self.model.train()
        losses, display_losses = self.train_step(data, epoch=self.current_epoch, iteration=self.current_iter)

        # Log iteration losses
        if is_main_process() and self.current_iter % getattr(self.cfg.trainer, 'log_freq_iter') == 0:
            self.log_losses(losses, self.current_iter, log_by='iter')
            self.logger.info(f"Iter {self.current_iter} | " + " | ".join([f"{k}: {v:.4f}" for k, v in display_losses.items()]))

        # Update iteration counter
        self.current_iter += 1

        return losses

    def train_step(self, data: Dict[str, Any], epoch=None, iteration=None) -> Dict[str, Any]:
        """
        Training step. Sets input, optimizes parameters, returns losses.

        Args:
            data: Input batch data
            epoch: Current epoch
            iteration: Current iteration

        Returns:
            Dict[str, Any]: Dictionary with loss values and display losses
        """
        # Set input data
        if hasattr(self.model, 'set_input'):
            self.model.set_input(data)

        # Optimize parameters
        if hasattr(self.model, 'optimize_parameters'):
            losses = self.model.optimize_parameters(epoch=epoch, iteration=iteration)

            # Simplified display losses
            display_losses = {}
            for k, v in losses.items():
                if isinstance(v, (int, float)):
                    display_losses[k] = v

            return losses, display_losses
        else:
            raise NotImplementedError("Model must implement optimize_parameters or subclass must override train_step")

    def save_checkpoint(self, epoch: int, iter_count: int = None, is_best=False, name=None):
        """
        Save checkpoint

        Args:
            epoch: Current epoch
            iter_count: Current iteration count
            is_best: Whether this is the best model
            name: Checkpoint name

        Returns:
            str: Saved file path, or None if save failed
        """
        if not is_main_process():
            return None

        try:
            if hasattr(self.model, 'save_networks'):
                if name is not None:
                    checkpoint_path = self.model.save_networks(
                        save_dir=self.checkpoint_dir,
                        epoch=epoch,
                        iter_count=iter_count,
                        prefix=name,
                        is_best=is_best
                    )
                else:
                    checkpoint_path = self.model.save_networks(
                        save_dir=self.checkpoint_dir,
                        epoch=epoch,
                        iter_count=iter_count,
                        is_best=is_best
                    )

                if checkpoint_path:
                    self.logger.info(f"Checkpoint saved to {checkpoint_path}")
                    return checkpoint_path
            else:
                # Fallback to traditional method
                checkpoint = {
                    'model_state': self.model.state_dict() if hasattr(self.model, 'state_dict') else None,
                    'optimizer_state': self.model.get_optimizer_state() if hasattr(self.model, 'get_optimizer_state') else None,
                    'current_iter': self.current_iter,
                    'current_epoch': self.current_epoch,
                    'cfg': OmegaConf.to_container(self.cfg, resolve=True)
                }

                os.makedirs(self.checkpoint_dir, exist_ok=True)

                if name is not None:
                    checkpoint_path = os.path.join(self.checkpoint_dir, f'{name}.pth')
                else:
                    checkpoint_path = os.path.join(self.checkpoint_dir, f'iter_{self.current_iter}.pth')

                torch.save(checkpoint, checkpoint_path)
                self.logger.info(f"Checkpoint saved to {checkpoint_path}")

                # Save latest checkpoint
                latest_path = os.path.join(self.checkpoint_dir, 'latest.pth')
                torch.save(checkpoint, latest_path)

                if is_best:
                    best_path = os.path.join(self.checkpoint_dir, 'best.pth')
                    shutil.copy(latest_path, best_path)
                    self.logger.info(f"Best model saved to {best_path}")

                return checkpoint_path

        except Exception as e:
            self.logger.error(f"Error saving checkpoint: {str(e)}", exc_info=True)
            return None

    def load_checkpoint(self, checkpoint_path):
        """
        Load checkpoint

        Args:
            checkpoint_path: Path to checkpoint

        Returns:
            dict: Dictionary containing resume state information
        """
        if not os.path.exists(checkpoint_path):
            self.logger.error(f"Checkpoint not found: {checkpoint_path}")
            return {}

        self.logger.info(f"Loading checkpoint from {checkpoint_path}")
        resume_state = {}

        try:
            if hasattr(self.model, 'load_networks'):
                resume_info = self.model.load_networks(checkpoint_path)
                if resume_info and isinstance(resume_info, dict):
                    if 'epoch' in resume_info:
                        self.current_epoch = resume_info['epoch']
                        resume_state['epoch'] = resume_info['epoch']
                        self.logger.info(f"Resumed from epoch: {resume_info['epoch']}")

                    if 'iteration' in resume_info:
                        self.current_iter = resume_info['iteration']
                        resume_state['iteration'] = resume_info['iteration']
                        self.logger.info(f"Resumed from iteration: {resume_info['iteration']}")
            else:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)

                if 'model_state' in checkpoint and checkpoint['model_state'] is not None:
                    if hasattr(self.model, 'load_state_dict'):
                        try:
                            self.model.load_state_dict(checkpoint['model_state'])
                            self.logger.info("Model state loaded successfully")
                        except Exception as e:
                            self.logger.warning(f"Error loading model state: {str(e)}")
                            try:
                                self.model.load_state_dict(checkpoint['model_state'], strict=False)
                                self.logger.info("Model state partially loaded (non-strict mode)")
                            except Exception as e2:
                                self.logger.error(f"Failed to load model state: {str(e2)}")

                if 'optimizer_state' in checkpoint and checkpoint['optimizer_state'] is not None:
                    if hasattr(self.model, 'load_optimizer_state'):
                        try:
                            self.model.load_optimizer_state(checkpoint['optimizer_state'])
                            self.logger.info("Optimizer state loaded successfully")
                        except Exception as e:
                            self.logger.warning(f"Error loading optimizer state: {str(e)}")

                if 'current_iter' in checkpoint:
                    self.current_iter = checkpoint['current_iter']
                    resume_state['iteration'] = checkpoint['current_iter']
                    self.logger.info(f"Resumed from iteration: {checkpoint['current_iter']}")

                if 'current_epoch' in checkpoint:
                    self.current_epoch = checkpoint['current_epoch']
                    resume_state['epoch'] = checkpoint['current_epoch']
                    self.logger.info(f"Resumed from epoch: {checkpoint['current_epoch']}")

            self.logger.info(f"Checkpoint loaded successfully. Current iter: {self.current_iter}, Current epoch: {self.current_epoch}")

        except Exception as e:
            self.logger.error(f"Error loading checkpoint: {str(e)}", exc_info=True)
            resume_state = {}

        return resume_state

    def log_losses(self, losses, step, log_by='iter', prefix='Train'):
        """
        Log losses to TensorBoard

        Args:
            losses: Dictionary of losses
            step: Current step
            log_by: Logging mode, 'iter' or 'epoch'
            prefix: Prefix for tensorboard
        """
        if not is_main_process() or not hasattr(self, 'writer'):
            return

        for loss_name, loss_value in losses.items():
            if isinstance(loss_value, (int, float)):
                if math.isnan(loss_value):
                    loss_value = -10
                self.writer.add_scalar(f'{prefix}/{loss_name}/{log_by}', loss_value, step)
