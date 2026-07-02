import torch
from tqdm import tqdm
import logging
from omegaconf import DictConfig
from typing import Dict, Any

from trainer import register_trainer
from trainer._base_trainer import BaseTrainer


@register_trainer('cyclegan')
class CycleGANTrainer(BaseTrainer):
    """
    Trainer for CycleGAN-based image translation and anomaly detection.
    Supports standard CycleGAN and AMS (Anomaly Mapping Suppression) variants.
    """

    def __init__(self,
                 cfg: DictConfig,
                 exp_dir: str,
                 checkpoint_dir: str,
                 tensorboard_dir: str):
        """Initialize CycleGAN trainer"""
        super().__init__(cfg, exp_dir, checkpoint_dir, tensorboard_dir)

    def train_step(self, data: Dict[str, Any], epoch=None, iteration=None) -> Dict[str, Any]:
        """
        Training step for CycleGAN models.

        Args:
            data: Input batch data
            epoch: Current epoch
            iteration: Current iteration

        Returns:
            Dict[str, Any]: Dictionary with loss values and display losses
        """
        # Set input data
        self.model.set_input(data)

        # Optimize parameters
        losses = self.model.optimize_parameters(epoch=epoch, iteration=iteration)

        # Build display losses
        display_losses = {
            'loss_cycle_A': losses.get('cycle_A', 0),
            'loss_cycle_B': losses.get('cycle_B', 0),
            'D(A)': losses.get('D(A)', 0),
            'D(G(A))': losses.get('D(G(A))', 0),
            'D(B)': losses.get('D(B)', 0),
            'D(G(B))': losses.get('D(G(B))', 0),
            'loss_G': losses.get('G', 0),
        }

        # Add identity losses if applicable
        if 'idt_A' in losses:
            display_losses['loss_idt_A'] = losses.get('idt_A', 0)
            display_losses['loss_idt_B'] = losses.get('idt_B', 0)

        # Add AMS-specific losses if applicable
        if self.use_ams:
            display_losses['loss_con_A'] = losses.get('con_A', 0)
            display_losses['loss_con_B'] = losses.get('con_B', 0)
            display_losses['loss_con_rec_A'] = losses.get('con_rec_A', 0)
            display_losses['loss_con_rec_B'] = losses.get('con_rec_B', 0)
            display_losses['loss_sup_A'] = losses.get('sup_A', 0)
            display_losses['loss_sup_B'] = losses.get('sup_B', 0)
            display_losses['loss_anomaly_rec_A'] = losses.get('anomaly_rec_A', 0)
            display_losses['loss_anomaly_rec_B'] = losses.get('anomaly_rec_B', 0)
            display_losses['loss_G_A_anomaly'] = losses.get('G_A_anomaly', 0)
            display_losses['loss_G_B_anomaly'] = losses.get('G_B_anomaly', 0)
            display_losses['loss_D_A_anomaly'] = losses.get('D_A_anomaly', 0)
            display_losses['loss_D_B_anomaly'] = losses.get('D_B_anomaly', 0)

        return losses, display_losses
