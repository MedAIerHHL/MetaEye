import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import itertools
from typing import Dict, Any, List, Tuple, Optional, Union
import logging

from . import register_model
from ._base_model import BaseModel
from .unet import UNet, UNetEncoder, UNetDecoder, BottleneckBlock
from .discriminator import PatchDiscriminator
from .networks import weights_init
from loss.gan_loss import GANLoss
from loss.common_loss import get_loss_fn

logger = logging.getLogger(__name__)


class CycleGANGenerator(UNet):
    """
    CycleGAN generator based on UNet architecture with multiple ResBlocks
    after each downsampling and before each upsampling.
    """


@register_model('cyclegan')
class CycleGANModel(BaseModel):
    """
    CycleGAN model implementation for unpaired image-to-image translation.
    
    Contains two generators and two discriminators:
    - Generator G_A: Translates images from domain A to domain B
    - Generator G_B: Translates images from domain B to domain A
    - Discriminator D_A: Determines if images in domain B are real or generated
    - Discriminator D_B: Determines if images in domain A are real or generated
    
    Loss functions include:
    - Adversarial loss: Makes generated images look realistic in target domain
    - Cycle consistency loss: Ensures A->B->A and B->A->B transformations recover original images
    - Identity loss (optional): When input is already in target domain, generator should be close to identity mapping
    """
    
    def __init__(self, cfg):
        """Initialize the CycleGAN model."""
        super().__init__(cfg)
        
        # --- Model Parameters ---
        self.in_channels = getattr(cfg.model, 'in_channels')
        self.out_channels = getattr(cfg.model, 'out_channels', self.in_channels)
        self.g_channel_mult = getattr(cfg.model, 'g_channel_mult')
        self.d_channel_mult = getattr(cfg.model, 'd_channel_mult')
        self.norm_type = getattr(cfg.model, 'norm_type')
        self.act_type = getattr(cfg.model, 'act_type')
        self.use_spectral_norm = getattr(cfg.model, 'use_spectral_norm')
        self.dims = getattr(cfg.model, 'dims')
        self.output_activation = getattr(cfg.model, 'output_activation')
        self.num_res_blocks = getattr(cfg.model, 'num_res_blocks')
        self.pool_size = getattr(cfg.model, 'pool_size')
        self.gan_mode = getattr(cfg.model, 'gan_mode')
        self.ams_D = getattr(cfg.model, 'ams_D')
        
        # --- Loss Parameters ---
        if self.is_train:
            self.lambda_A = getattr(cfg.trainer.loss, 'lambda_A')
            self.lambda_B = getattr(cfg.trainer.loss, 'lambda_B')
            self.lambda_identity = getattr(cfg.trainer.loss, 'lambda_identity')
            self.lambda_gan = getattr(cfg.trainer.loss, 'lambda_gan')
            
            self.loss_names.extend(['D_A', 'G_A', 'cycle_A', 'D_B', 'G_B', 'cycle_B'])
            if self.lambda_identity > 0:
                self.loss_names.extend(['idt_A', 'idt_B'])
            
            # Update frequency for generators and discriminators
            self.g_update_freq = getattr(cfg.trainer.optimizer, 'g_update_freq')
            self.d_update_freq = getattr(cfg.trainer.optimizer, 'd_update_freq')
            
            # Learning rates
            self.g_lr = getattr(cfg.trainer.optimizer, 'g_lr')
            self.d_lr = getattr(cfg.trainer.optimizer, 'd_lr')
            
            if self.use_ams:
                self.constraint_ABA = getattr(cfg.trainer.loss, 'constraint_ABA')
                self.constraint_BAB = getattr(cfg.trainer.loss, 'constraint_BAB')
        
        # --- Visual Names ---
        # self.visual_names = ['real_A', 'fake_B', 'rec_A', 'real_B', 'fake_A', 'rec_B']
        # if self.is_train and self.lambda_identity > 0:
        #     self.visual_names.extend(['idt_A', 'idt_B'])
        
        # --- Initialize counters ---
        self.global_step_counter = 0
        
        # --- Image pools for discriminator training ---
        if self.is_train and self.pool_size > 0:
            self.fake_A_pool = ImagePool(self.pool_size)
            self.fake_B_pool = ImagePool(self.pool_size)
    
    def initialize_networks(self):
        """Initialize all networks: generators and discriminators."""
        # Create generator G_A: A -> B
        self.netG_A = CycleGANGenerator(
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            channel_mult=self.g_channel_mult,
            norm_type=self.norm_type,
            act_type=self.act_type,
            use_spectral_norm=self.use_spectral_norm,
            dims=self.dims,
            output_activation=self.output_activation,
            num_res_blocks=self.num_res_blocks
        )
        
        # Create generator G_B: B -> A
        self.netG_B = CycleGANGenerator(
            in_channels=self.in_channels, 
            out_channels=self.out_channels,
            channel_mult=self.g_channel_mult,
            norm_type=self.norm_type,
            act_type=self.act_type,
            use_spectral_norm=self.use_spectral_norm,
            dims=self.dims,
            output_activation=self.output_activation,
            num_res_blocks=self.num_res_blocks
        )
        
        if self.is_train:
            # Create discriminator D_A: Determines if images in domain B are real or generated
            self.netD_A = PatchDiscriminator(
                in_channels=self.in_channels,
                channel_mult=self.d_channel_mult,
                n_layers=len(self.d_channel_mult),
                norm_type=self.norm_type,
                act_type=self.act_type,
                use_spectral_norm=self.use_spectral_norm,
                dims=self.dims
            )
            
            # Create discriminator D_B: Determines if images in domain A are real or generated
            self.netD_B = PatchDiscriminator(
                in_channels=self.in_channels,
                channel_mult=self.d_channel_mult,
                n_layers=len(self.d_channel_mult),
                norm_type=self.norm_type,
                act_type=self.act_type,
                use_spectral_norm=self.use_spectral_norm,
                dims=self.dims
            )
        
        # Register networks in the networks dictionary
        self.networks = {
            'G_A': self.netG_A,
            'G_B': self.netG_B
        }
        
        if self.is_train:
            self.networks.update({
                'D_A': self.netD_A,
                'D_B': self.netD_B
            })
        
        # Initialize network weights
        self.init_weights_randomly()
    
    # def get_optimizer_parameters(self):
    #     """Get parameters for optimizers, grouped by network."""
    #     params = []
    #     # We don't use this method as we need separate optimizers for G and D
    #     return params
    
    def initialize_optimizers(self, parameters_list=None, scheduler_config={}):
        """Initialize optimizers and schedulers for generators and discriminators."""
        if self.is_train:
            # Create generator optimizer (combines G_A and G_B parameters)
            params_G = itertools.chain(self.netG_A.parameters(), self.netG_B.parameters())
            self.optimizer_G = optim.Adam(
                params_G, 
                lr=self.g_lr, 
                betas=(self.beta1, self.beta2)
            )
            
            # Create discriminator optimizer (combines D_A and D_B parameters)
            params_D = itertools.chain(self.netD_A.parameters(), self.netD_B.parameters())
            self.optimizer_D = optim.Adam(
                params_D,
                lr=self.d_lr,
                betas=(self.beta1, self.beta2)
            )
            
            # Update optimizers dictionary
            self.optimizers = {
                'G': self.optimizer_G,
                'D': self.optimizer_D
            }
            
            # Create schedulers if needed
            if not scheduler_config:
                scheduler_config = getattr(self.cfg.trainer.optimizer, 'scheduler', {})
            
            # Create schedulers for G and D
            self.scheduler_G = self.create_scheduler(self.optimizer_G, scheduler_config)
            self.scheduler_D = self.create_scheduler(self.optimizer_D, scheduler_config)
            
            # Update schedulers dictionary
            if self.scheduler_G:
                self.schedulers['G'] = self.scheduler_G
            if self.scheduler_D:
                self.schedulers['D'] = self.scheduler_D
    
    def initialize_loss_functions(self):
        """Initialize loss functions for CycleGAN."""
        if self.is_train:
            # Initialize base losses from parent class
            super().initialize_loss_functions()
            
            # GAN loss
            self.criterionGAN = GANLoss(self.gan_mode).to(self.device)
            
            # Cycle consistency loss
            self.criterionCycle = nn.L1Loss()
            
            # Identity loss
            self.criterionIdt = nn.L1Loss()
    
    def forward(self):
        """Forward pass through the model."""
        # G_A: A -> B
        self.fake_B, _ = self.netG_A(self.real_A)
        
        # G_B: B -> A
        self.fake_A, _ = self.netG_B(self.real_B)
        
        # Cycle A: A -> B -> A
        self.rec_A, _ = self.netG_B(self.fake_B)
        
        # Cycle B: B -> A -> B
        self.rec_B, _ = self.netG_A(self.fake_A)
        
        # Identity mappings (if lambda_identity > 0)
        if self.is_train and self.lambda_identity > 0:
            self.idt_A, _ = self.netG_A(self.real_B)  # G_A should be identity if real_B is input
            self.idt_B, _ = self.netG_B(self.real_A)  # G_B should be identity if real_A is input
        
        # Process anomaly images if in training mode with AMS
        if self.is_train and self.use_ams:
            # ----- Process A domain anomaly image -----
            # Cycle consistency A_anomaly -> B_anomaly -> A_anomaly
            if self.constraint_ABA:
                # G_A: A_anomaly -> B_anomaly
                self.fake_B_anomaly, _ = self.netG_A(self.real_A_anomaly)
                self.rec_A_anomaly, _ = self.netG_B(self.fake_B_anomaly)
                
                # Calculate A domain reconstructed anomaly difference (only in anomaly region)
                self.rec_anomaly_diff = (self.real_A_anomaly - self.rec_A_anomaly) * self.anomaly_mask
            else:
                # If ABA constraint is not enabled, still compute results for visualization, but don't use for loss
                with torch.no_grad():
                    self.fake_B_anomaly, _ = self.netG_A(self.real_A_anomaly)
                    self.rec_A_anomaly, _ = self.netG_B(self.fake_B_anomaly)
                    self.rec_anomaly_diff = (self.real_A_anomaly - self.rec_A_anomaly) * self.anomaly_mask
            
            # ----- Process B domain anomaly image (if BAB constraint is enabled) -----
            if self.constraint_BAB and hasattr(self, 'real_B_anomaly'):
                # G_B: B_anomaly -> A_anomaly
                self.fake_A_anomaly, _ = self.netG_B(self.real_B_anomaly)
                
                # Cycle consistency B_anomaly -> A_anomaly -> B_anomaly
                self.rec_B_anomaly, _ = self.netG_A(self.fake_A_anomaly)
                
                # Calculate B domain reconstructed anomaly difference (only in anomaly region)
                self.rec_anomaly_diff_B = (self.real_B_anomaly - self.rec_B_anomaly) * self.anomaly_mask_B
        
        # If in evaluation mode, compute losses but don't backpropagate
        if not self.is_train:
            self.compute_losses_for_eval(self.paired_flags)
            torch.cuda.empty_cache()
    
    def forward_for_eval(self):
        """Forward pass for evaluation."""
        self.forward()
    
    def backward_D_basic(self, netD, real, fake):
        """Calculate GAN loss for the discriminator."""
        # Real
        pred_real, _ = netD(real)
        loss_D_real = self.criterionGAN(pred_real, True, for_discriminator=True)
        
        # Fake
        pred_fake, _ = netD(fake.detach())  # Detach to avoid backprop to generator
        loss_D_fake = self.criterionGAN(pred_fake, False, for_discriminator=True)
        
        # Combined loss and calculate gradients
        loss_D = (loss_D_real + loss_D_fake) * 0.5 * self.lambda_gan
        loss_D.backward()
        
        # Calculate discriminator scores for logging
        scores = {
            'real_score': pred_real.mean().item(),
            'fake_score': pred_fake.mean().item()
        }
        
        return loss_D, scores
    
    def backward_D_A(self):
        """Calculate GAN loss for discriminator D_A."""
        # Use image pool for fake images to reduce model oscillation
        # fake_B = self.fake_B_pool.query(self.fake_B)
        fake_B = self.fake_B
        
        # Calculate discriminator D_A loss
        self.loss_D_A, self.scores_D_A = self.backward_D_basic(self.netD_A, self.real_B, fake_B)
        
        # Handle anomaly images if AMS is enabled
        if self.is_train and self.use_ams and self.ams_D and hasattr(self, 'fake_B_anomaly'):
            # Calculate discriminator loss for anomaly-generated images
            # fake_B_anomaly = self.fake_B_pool.query(self.fake_B_anomaly)
            fake_B_anomaly = self.fake_B_anomaly.detach()
            self.loss_D_A_anomaly, self.scores_D_A_anomaly = self.backward_D_basic(
                self.netD_A, self.real_B.detach(), fake_B_anomaly)
            
            # Add anomaly loss to total discriminator loss
            self.loss_D_A += self.loss_D_A_anomaly
        else:
            self.loss_D_A_anomaly = torch.tensor(0.0, device=self.device)
    
    def backward_D_B(self):
        """Calculate GAN loss for discriminator D_B."""
        # Use image pool for fake images to reduce model oscillation
        # fake_A = self.fake_A_pool.query(self.fake_A)
        fake_A = self.fake_A
        
        # Calculate discriminator D_B loss
        self.loss_D_B, self.scores_D_B = self.backward_D_basic(self.netD_B, self.real_A, fake_A)
        
        # Handle anomaly images if AMS is enabled and B domain anomaly exists
        if self.is_train and self.use_ams and self.ams_D and hasattr(self, 'fake_A_anomaly'):
            # Calculate discriminator loss for anomaly-generated images
            # fake_A_anomaly = self.fake_A_pool.query(self.fake_A_anomaly)
            fake_A_anomaly = self.fake_A_anomaly.detach()
            self.loss_D_B_anomaly, self.scores_D_B_anomaly = self.backward_D_basic(
                self.netD_B, self.real_A.detach(), fake_A_anomaly)
            # Add anomaly loss to total discriminator loss
            self.loss_D_B += self.loss_D_B_anomaly
        else:
            self.loss_D_B_anomaly = torch.tensor(0.0, device=self.device)
    
    def backward_G(self):
        """Calculate the loss for generators G_A and G_B."""
        # Identity loss
        if self.lambda_identity > 0:
            # G_A should be identity if real_B is input
            self.loss_idt_A = self.criterionIdt(self.idt_A, self.real_B) * self.lambda_A * self.lambda_identity
            # G_B should be identity if real_A is input
            self.loss_idt_B = self.criterionIdt(self.idt_B, self.real_A) * self.lambda_B * self.lambda_identity
        else:
            self.loss_idt_A = torch.tensor(0.0, device=self.device)
            self.loss_idt_B = torch.tensor(0.0, device=self.device)
        
        # GAN loss D_A(G_A(A))
        pred_fake_B, _ = self.netD_A(self.fake_B)
        self.loss_G_A = self.criterionGAN(pred_fake_B, True, for_discriminator=False) * self.lambda_gan
        
        # GAN loss D_B(G_B(B))
        pred_fake_A, _ = self.netD_B(self.fake_A)
        self.loss_G_B = self.criterionGAN(pred_fake_A, True, for_discriminator=False) * self.lambda_gan
        
        # Forward cycle loss || G_B(G_A(A)) - A||
        self.loss_cycle_A = self.criterionCycle(self.rec_A, self.real_A) * self.lambda_A
        
        # Backward cycle loss || G_A(G_B(B)) - B||
        self.loss_cycle_B = self.criterionCycle(self.rec_B, self.real_B) * self.lambda_B
        
        # Initialize AMS losses
        self.loss_con_bottleneck_A = torch.tensor(0.0, device=self.device)
        self.loss_con_bottleneck_B = torch.tensor(0.0, device=self.device)
        self.loss_con_rec_A = torch.tensor(0.0, device=self.device)
        self.loss_con_rec_B = torch.tensor(0.0, device=self.device)
        self.loss_sup_A = torch.tensor(0.0, device=self.device)
        self.loss_sup_B = torch.tensor(0.0, device=self.device)
        self.loss_G_A_anomaly = torch.tensor(0.0, device=self.device)
        self.loss_G_B_anomaly = torch.tensor(0.0, device=self.device)
        self.loss_anomaly_rec_A = torch.tensor(0.0, device=self.device)
        self.loss_anomaly_rec_B = torch.tensor(0.0, device=self.device)
        
        # Add AMS losses if enabled
        if self.is_train and self.use_ams:
            # ABA path constraints
            if self.constraint_ABA:
                # A->B and A_anomaly->B should be close (consistency constraint)
                if self.lambda_con_bottleneck > 0:
                    self.loss_con_bottleneck_A = self.criterionConBottleneck(
                        self.fake_B_anomaly, self.fake_B
                    ) * self.lambda_con_bottleneck * self.lambda_A
                
                # A->B->A and A_anomaly->B->A_anomaly should maintain consistency (suppression constraint)
                if self.lambda_sup > 0:
                    self.loss_sup_A = self.criterionSup(
                        self.rec_A_anomaly, self.real_A
                    ) * self.lambda_sup * self.lambda_A
                
                if self.lambda_con_rec > 0:
                    self.loss_con_rec_A = self.criterionConRec(
                        self.rec_A_anomaly, self.rec_A
                    ) * self.lambda_con_rec * self.lambda_A
                
                # Calculate A domain anomaly reconstruction loss
                if self.lambda_anomaly_rec > 0:
                    self.loss_anomaly_rec_A = self.compute_anomaly_reconstruction_loss_A() * self.lambda_anomaly_rec * self.lambda_A
                
                if self.ams_D and hasattr(self, 'fake_B_anomaly'):
                    # Add GAN loss for anomaly A images
                    pred_fake_B_anomaly, _ = self.netD_A(self.fake_B_anomaly)
                    self.loss_G_A_anomaly = self.criterionGAN(pred_fake_B_anomaly, True, for_discriminator=False) * self.lambda_gan * self.lambda_A
            
            # BAB path constraints
            if self.constraint_BAB and hasattr(self, 'real_B_anomaly'):
                # B->A and B_anomaly->A_anomaly should be close (consistency constraint)
                if self.lambda_con_bottleneck > 0:
                    self.loss_con_bottleneck_B = self.criterionConBottleneck(
                        self.fake_A_anomaly, self.fake_A
                    ) * self.lambda_con_bottleneck * self.lambda_B
                
                # B->A->B and B_anomaly->A_anomaly->B_anomaly should maintain consistency (suppression constraint)
                if self.lambda_sup > 0:
                    self.loss_sup_B = self.criterionSup(
                        self.rec_B_anomaly, self.real_B
                    ) * self.lambda_sup * self.lambda_B
                
                if self.lambda_con_rec > 0:
                    self.loss_con_rec_B = self.criterionConRec(
                        self.rec_B_anomaly, self.rec_B
                    ) * self.lambda_con_rec * self.lambda_B
                
                # Calculate B domain anomaly reconstruction loss
                if self.lambda_anomaly_rec > 0:
                    self.loss_anomaly_rec_B = self.compute_anomaly_reconstruction_loss_B() * self.lambda_anomaly_rec * self.lambda_B
                
                if self.ams_D and hasattr(self, 'fake_A_anomaly'):
                    # Add GAN loss for anomaly B images
                    pred_fake_A_anomaly, _ = self.netD_B(self.fake_A_anomaly)
                    self.loss_G_B_anomaly = self.criterionGAN(pred_fake_A_anomaly, True, for_discriminator=False) * self.lambda_gan * self.lambda_B
        
        # Combined loss and calculate gradients
        self.loss_G = (self.loss_G_A + self.loss_G_B + 
                       self.loss_cycle_A + self.loss_cycle_B + 
                       self.loss_idt_A + self.loss_idt_B +
                       self.loss_con_bottleneck_A + self.loss_con_bottleneck_B + 
                       self.loss_sup_A + self.loss_sup_B +
                       self.loss_con_rec_A + self.loss_con_rec_B +
                       self.loss_G_A_anomaly + self.loss_G_B_anomaly +
                       self.loss_anomaly_rec_A + self.loss_anomaly_rec_B)
        
        self.loss_G.backward()
    
    def optimize_parameters(self, epoch=None, iteration=None, total_iters=None):
        """Update network weights; it will be called in every training iteration."""
        # Forward
        self.forward()
        
        # Increment global step counter
        self.global_step_counter += 1
        
        # Update G
        update_g = (self.global_step_counter % self.g_update_freq == 0)
        if update_g:
            # Enable backprop for G_A and G_B (no gradients for D networks)
            self.set_requires_grad([self.netD_A, self.netD_B], False)
            
            # Update generators
            self.optimizer_G.zero_grad()
            self.backward_G()
            self.optimizer_G.step()
        
        # Update D
        update_d = (self.global_step_counter % self.d_update_freq == 0)
        if update_d:
            # Enable backprop for D_A and D_B
            self.set_requires_grad([self.netD_A, self.netD_B], True)
            
            # Update D_A
            self.optimizer_D.zero_grad()
            self.backward_D_A()
            self.backward_D_B()
            self.optimizer_D.step()
        
        # Update learning rate
        if epoch is not None and hasattr(self, 'schedulers') and self.schedulers:
            self.update_learning_rate(epoch=epoch, iteration=iteration, total_iters=total_iters)
        
        # Collect all losses for logging
        self.losses = {
            'cycle_A': getattr(self, 'loss_cycle_A', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_cycle_A') else 0,
            'cycle_B': getattr(self, 'loss_cycle_B', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_cycle_B') else 0,
            'D(A)': getattr(self, 'scores_D_B', {}).get('real_score') if hasattr(self, 'scores_D_B') else 0,
            'D(G(B))': getattr(self, 'scores_D_B', {}).get('fake_score') if hasattr(self, 'scores_D_B') else 0,
            'D(B)': getattr(self, 'scores_D_A', {}).get('real_score') if hasattr(self, 'scores_D_A') else 0,
            'D(G(A))': getattr(self, 'scores_D_A', {}).get('fake_score') if hasattr(self, 'scores_D_A') else 0,
            'D_A': getattr(self, 'loss_D_A', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_D_A') else 0,
            'G_A': getattr(self, 'loss_G_A', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_G_A') else 0,
            'D_B': getattr(self, 'loss_D_B', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_D_B') else 0,
            'G_B': getattr(self, 'loss_G_B', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_G_B') else 0,
            'G': getattr(self, 'loss_G', torch.tensor(0.0)).item(), # if hasattr(self, 'loss_G') else 0,
        }
        
        # Add identity losses if applicable
        if self.lambda_identity > 0:
            self.losses['idt_A'] = getattr(self, 'loss_idt_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_idt_A') else 0
            self.losses['idt_B'] = getattr(self, 'loss_idt_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_idt_B') else 0
        
        # Add AMS-related losses if applicable
        if self.use_ams:
            # Add consistency losses
            self.losses['con_A'] = getattr(self, 'loss_con_bottleneck_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_con_A') else 0
            self.losses['con_B'] = getattr(self, 'loss_con_bottleneck_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_con_B') else 0
            
            self.losses['con_rec_A'] = getattr(self, 'loss_con_rec_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_con_rec_A') else 0
            self.losses['con_rec_B'] = getattr(self, 'loss_con_rec_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_con_rec_B') else 0
            
            # Add suppression loss
            self.losses['sup_A'] = getattr(self, 'loss_sup_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_sup_A') else 0
            self.losses['sup_B'] = getattr(self, 'loss_sup_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_sup_B') else 0
            
            # Add anomaly reconstruction loss
            self.losses['anomaly_rec_A'] = getattr(self, 'loss_anomaly_rec_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_anomaly_rec_A') else 0
            self.losses['anomaly_rec_B'] = getattr(self, 'loss_anomaly_rec_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_anomaly_rec_B') else 0
            
            # Add GAN losses for anomaly images
            self.losses['G_A_anomaly'] = getattr(self, 'loss_G_A_anomaly', torch.tensor(0.0)).item() # if hasattr(self, 'loss_G_A_anomaly') else 0
            self.losses['G_B_anomaly'] = getattr(self, 'loss_G_B_anomaly', torch.tensor(0.0)).item() # if hasattr(self, 'loss_G_B_anomaly') else 0
            self.losses['D_A_anomaly'] = getattr(self, 'loss_D_A_anomaly', torch.tensor(0.0)).item() # if hasattr(self, 'loss_D_A_anomaly') else 0
            self.losses['D_B_anomaly'] = getattr(self, 'loss_D_B_anomaly', torch.tensor(0.0)).item() # if hasattr(self, 'loss_D_B_anomaly') else 0
            
            # Add anomaly reconstruction loss
            self.losses['anomaly_rec_A'] = getattr(self, 'loss_anomaly_rec_A', torch.tensor(0.0)).item() # if hasattr(self, 'loss_anomaly_rec_A') else 0
            self.losses['anomaly_rec_B'] = getattr(self, 'loss_anomaly_rec_B', torch.tensor(0.0)).item() # if hasattr(self, 'loss_anomaly_rec_B') else 0
        
        return self.losses
    
    def set_input(self, input_data):
        """Set input data, including normal and anomaly images and masks."""
        # Call parent class implementation first
        super().set_input(input_data)
        
        # Get B domain images
        if 'B_img' in input_data:
            self.real_B = input_data['B_img'].to(self.device)
        else:
            raise ValueError("Input data must contain 'B_img' key for CycleGAN")
        
        # Handle B domain anomaly images and masks if AMS is enabled
        if self.is_train and self.use_ams:
            # B domain anomaly images
            if 'B_anomaly' in input_data:
                self.real_B_anomaly = input_data['B_anomaly'].to(self.device)
                
                # B domain anomaly mask
                if 'B_mask' in input_data:
                    self.anomaly_mask_B = input_data['B_mask'].to(self.device)
                    # Ensure mask has same spatial dimensions as image
                    if self.anomaly_mask_B.ndim == self.real_B.ndim - 1:
                        self.anomaly_mask_B = self.anomaly_mask_B.unsqueeze(1)  # Add channel dim
                    
                    # Broadcast mask channel dim if necessary
                    if self.anomaly_mask_B.shape[1] == 1 and self.real_B.shape[1] > 1:
                        self.anomaly_mask_B = self.anomaly_mask_B.expand_as(self.real_B)
                    
                    # Calculate B domain anomaly difference
                    self.anomaly_diff_B = (self.real_B_anomaly - self.real_B) * self.anomaly_mask_B
    
    def compute_losses_for_eval(self, paired_flags=None):
        """Compute evaluation metrics, typically per sample/label."""
        with torch.no_grad():
            batch_size = self.real_A.size(0)
            
            # Get labels if available
            labels = self.labels[1] if self.labels is not None and isinstance(self.labels, (list, tuple)) and len(self.labels) > 1 else None
            
            # Initialize label-specific loss dictionaries
            label_losses = {}
            if labels is not None:
                # Create loss lists for each unique label
                unique_labels = torch.unique(labels).cpu().numpy()
                for label in unique_labels:
                    label_val = int(label)
                    label_losses[f'label_{label_val}_cycle_A'] = []
                    label_losses[f'label_{label_val}_cycle_B'] = []
                    label_losses[f'label_{label_val}_translation_A'] = []
                    label_losses[f'label_{label_val}_translation_B'] = []
            
            # Calculate per-sample losses
            for i in range(batch_size):
                # Get current sample
                real_A_i = self.real_A[i:i+1]
                real_B_i = self.real_B[i:i+1]
                fake_A_i = self.fake_A[i:i+1]
                fake_B_i = self.fake_B[i:i+1]
                rec_A_i = self.rec_A[i:i+1]
                rec_B_i = self.rec_B[i:i+1]
                
                # Calculate cycle consistency losses
                cycle_A_loss = F.l1_loss(rec_A_i, real_A_i, reduction='mean')
                cycle_B_loss = F.l1_loss(rec_B_i, real_B_i, reduction='mean')
                
                # Calculate translation losses for paired samples
                is_paired = paired_flags is not None and i < len(paired_flags) and paired_flags[i]
                
                # Group losses by label if available
                if labels is not None:
                    current_label = int(labels[i].item())
                    
                    # Add cycle consistency losses
                    label_losses[f'label_{current_label}_cycle_A'].append(cycle_A_loss.item())
                    label_losses[f'label_{current_label}_cycle_B'].append(cycle_B_loss.item())
                    
                    # Add translation losses for paired samples
                    if is_paired:
                        translation_B_loss = F.l1_loss(fake_B_i, real_B_i, reduction='mean')
                        translation_A_loss = F.l1_loss(fake_A_i, real_A_i, reduction='mean')
                        label_losses[f'label_{current_label}_translation_A'].append(translation_A_loss.item())
                        label_losses[f'label_{current_label}_translation_B'].append(translation_B_loss.item())
            
            # Store all losses
            self.losses = label_losses
            return self.losses
    
    def compute_anomaly_reconstruction_loss(self):
        """
        Calculate anomaly reconstruction loss - focusing only on the masked anomaly regions.
        This method computes how well the model reconstructs the anomaly differences.
        """
        # Check if needed components are available
        if not hasattr(self, 'criterionAnomaly'):
            raise RuntimeError("criterionAnomaly not initialized. Is lambda_anomaly_rec > 0?")
        if not hasattr(self, 'rec_A_anomaly'):
            raise AttributeError("Missing 'rec_A_anomaly' for anomaly reconstruction loss.")
        if not hasattr(self, 'anomaly_diff'):
            raise AttributeError("Missing 'anomaly_diff' for anomaly reconstruction loss.")
        if not hasattr(self, 'anomaly_mask'):
            raise AttributeError("Missing 'anomaly_mask' for anomaly reconstruction loss.")
        
        # Calculate element-wise loss between reconstructed diff and ground truth diff
        elementwise_loss = self.criterionAnomaly(self.rec_anomaly_diff, self.anomaly_diff)
        
        # Apply mask and average over the masked region
        mask_sum = torch.sum(self.anomaly_mask) + 1e-8  # Avoid division by zero
        masked_loss = torch.sum(elementwise_loss * self.anomaly_mask) / mask_sum
        
        return masked_loss
    
    def compute_anomaly_reconstruction_loss_A(self):
        """
        Calculate A domain anomaly reconstruction loss - focusing only on the masked anomaly regions.
        """
        # Calculate element-wise L1 loss
        l1_diff = self.criterionAnomaly(self.rec_anomaly_diff, self.anomaly_diff)
        
        # Apply mask and average over the masked region
        mask_sum = torch.sum(self.anomaly_mask) + 1e-8  # Avoid division by zero
        masked_loss = torch.sum(l1_diff * self.anomaly_mask) / mask_sum
        
        return masked_loss
    
    def compute_anomaly_reconstruction_loss_B(self):
        """
        Calculate B domain anomaly reconstruction loss - focusing only on the masked anomaly regions.
        """
        # Calculate element-wise L1 loss
        l1_diff = self.criterionAnomaly(self.rec_anomaly_diff_B, self.anomaly_diff_B)
        
        # Apply mask and average over the masked region
        mask_sum = torch.sum(self.anomaly_mask_B) + 1e-8  # Avoid division by zero
        masked_loss = torch.sum(l1_diff * self.anomaly_mask_B) / mask_sum
        
        return masked_loss
    
    def set_requires_grad(self, nets, requires_grad=False):
        """Set requies_grad=False for all the networks to avoid unnecessary computations."""
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad


class ImagePool:
    """An image buffer that stores previously generated images."""
    def __init__(self, pool_size):
        """Initialize the ImagePool class.
        
        Args:
            pool_size (int): The size of image buffer, if pool_size=0, no buffer will be created.
        """
        self.pool_size = pool_size
        if self.pool_size > 0:  # create an empty pool
            self.num_imgs = 0
            self.images = []

    def query(self, images):
        """Return an image from the pool.
        
        Args:
            images (torch.Tensor): the latest generated images from the generator
        
        Returns:
            images from the buffer.
        
        By 50/100, the buffer will return input images.
        By 50/100, the buffer will return images previously stored in the buffer,
        and insert the current images to the buffer.
        """
        if self.pool_size == 0:  # if the buffer size is 0, do nothing
            return images
        
        return_images = []
        for image in images:
            image = torch.unsqueeze(image.detach(), 0)
            if self.num_imgs < self.pool_size:  # if the buffer is not full; keep inserting current images to the buffer
                self.num_imgs = self.num_imgs + 1
                self.images.append(image)
                return_images.append(image)
            else:
                p = torch.rand(1)[0]
                if p > 0.5:  # by 50% chance, the buffer will return a previously stored image, and insert the current image into the buffer
                    random_id = int(torch.randint(0, self.pool_size, (1,))[0])
                    tmp = self.images[random_id].clone()
                    self.images[random_id] = image
                    return_images.append(tmp)
                else:  # by another 50% chance, the buffer will return the current image
                    return_images.append(image)
        
        # Concatenate all images in the batch
        return_images = torch.cat(return_images, 0)
        return return_images 