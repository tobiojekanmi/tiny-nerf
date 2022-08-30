"""
Trainer class for NeRF.
"""
import torch
from torch import nn, optim
import matplotlib.pyplot as plt
from tqdm import trange
from typing import Tuple, Optional
import numpy as np

from .config import NeRFConfig
from .model import NeRF
from .encoder import PositionalEncoder
from .camera import Camera
from .sampling import RaySampler
from .rendering import VolumeRenderer, NeRFRenderer
from .dataset import LegoDataset
from .utils import EarlyStopping, crop_center, compute_psnr, plot_samples


class NeRFTrainer:
    """
    Trainer for NeRF model.
    """
    
    def __init__(
        self,
        config: NeRFConfig,
        dataset: LegoDataset,
        device: torch.device = torch.device('cpu')
    ):
        """
        Initialize NeRF trainer.
        
        Args:
            config: Complete NeRF configuration
            dataset: Dataset object
            device: torch device
        """
        self.config = config
        self.dataset = dataset
        self.device = device
        
        # Initialize components
        self._init_components()
    
    def _init_components(self):
        """Initialize all NeRF components."""
        # Encoders
        self.encoder = PositionalEncoder(self.config.encoder).to(self.device)
        
        if self.config.viewdirs_encoder is not None:
            self.viewdirs_encoder = PositionalEncoder(
                self.config.viewdirs_encoder
            ).to(self.device)
        else:
            self.viewdirs_encoder = None
        
        # Models
        self.coarse_model = NeRF(self.config.coarse_model).to(self.device)
        
        if self.config.use_fine_model and self.config.fine_model is not None:
            self.fine_model = NeRF(self.config.fine_model).to(self.device)
        else:
            self.fine_model = None
        
        # Camera
        self.camera = Camera(self.config.camera, self.device)
        
        # Sampler
        self.sampler = RaySampler(
            self.config.sampling,
            self.config.hierarchical_sampling,
            self.device
        )
        
        # Renderer
        self.volume_renderer = VolumeRenderer(self.config.rendering, self.device)
        self.renderer = NeRFRenderer(
            self.coarse_model,
            self.encoder,
            self.volume_renderer,
            self.fine_model,
            self.viewdirs_encoder,
            self.device
        )
        
        # Optimizer
        model_params = list(self.coarse_model.parameters())
        if self.fine_model is not None:
            model_params += list(self.fine_model.parameters())
        self.optimizer = optim.Adam(model_params, lr=self.config.training.lr)
        
        # Early stopping
        self.warmup_stopper = EarlyStopping(
            patience=self.config.training.early_stopping_patience,
            margin=self.config.training.early_stopping_margin
        )
    
    def train_step(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        target_img: torch.Tensor
    ) -> Tuple[float, torch.Tensor]:
        """
        Perform single training step.
        
        Args:
            rays_o: Ray origins [N, 3]
            rays_d: Ray directions [N, 3]
            target_img: Target RGB values [N, 3]
            
        Returns:
            loss: Loss value
            rgb_predicted: Predicted RGB values
        """
        self.coarse_model.train()
        if self.fine_model is not None:
            self.fine_model.train()
        
        # Render
        outputs = self.renderer.render(
            rays_o, rays_d,
            self.camera.near, self.camera.far,
            self.sampler,
            chunksize=self.config.training.chunksize,
            hierarchical=self.fine_model is not None
        )
        
        # Compute loss
        rgb_predicted = outputs['rgb_map']
        loss = nn.functional.mse_loss(rgb_predicted, target_img)
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item(), rgb_predicted
    
    def validate(
        self,
        testimg: torch.Tensor,
        testpose: torch.Tensor,
        height: int,
        width: int
    ) -> Tuple[float, torch.Tensor, dict]:
        """
        Perform validation.
        
        Args:
            testimg: Test image [H, W, 3]
            testpose: Test pose [4, 4]
            height: Image height
            width: Image width
            
        Returns:
            val_psnr: Validation PSNR
            rgb_predicted: Predicted image
            outputs: Full rendering outputs
        """
        self.coarse_model.eval()
        if self.fine_model is not None:
            self.fine_model.eval()
        
        with torch.no_grad():
            # Get rays
            rays_o, rays_d = self.camera.get_rays(testpose, height, width)
            rays_o = rays_o.reshape([-1, 3])
            rays_d = rays_d.reshape([-1, 3])
            
            # Render
            outputs = self.renderer.render(
                rays_o, rays_d,
                self.camera.near, self.camera.far,
                self.sampler,
                chunksize=self.config.training.chunksize,
                hierarchical=self.fine_model is not None
            )
            
            # Compute validation loss
            rgb_predicted = outputs['rgb_map']
            loss = nn.functional.mse_loss(rgb_predicted, testimg.reshape(-1, 3))
            val_psnr = -10. * torch.log10(loss)
        
        return val_psnr.item(), rgb_predicted, outputs
    
    def train(self) -> Tuple[bool, list, list]:
        """
        Train NeRF model.
        
        Returns:
            success: Whether training was successful
            train_psnrs: Training PSNR history
            val_psnrs: Validation PSNR history
        """
        train_data = self.dataset.get_training_data()
        test_data = self.dataset.get_test_data()
        
        images = train_data['images']
        poses = train_data['poses']
        testimg = test_data['image']
        testpose = test_data['pose']
        
        # Prepare rays if not using one_image_per_step
        if not self.config.training.one_image_per_step:
            rays_rgb = self.dataset.shuffle_rays()
            i_batch = 0
        
        train_psnrs = []
        val_psnrs = []
        iternums = []
        
        for i in trange(self.config.training.n_iters):
            # Get training data for this iteration
            if self.config.training.one_image_per_step:
                # Randomly pick an image
                target_img_idx = np.random.randint(images.shape[0])
                target_img = images[target_img_idx].to(self.device)
                
                # Center crop if needed
                if (self.config.training.center_crop and 
                    i < self.config.training.center_crop_iters):
                    target_img = crop_center(target_img)
                
                height, width = target_img.shape[:2]
                target_pose = poses[target_img_idx].to(self.device)
                
                # Get rays
                rays_o, rays_d = self.camera.get_rays(target_pose, height, width)
                rays_o = rays_o.reshape([-1, 3])
                rays_d = rays_d.reshape([-1, 3])
            else:
                # Get batch from shuffled rays
                batch = rays_rgb[i_batch:i_batch + self.config.training.batch_size]
                batch = torch.transpose(batch, 0, 1)
                rays_o, rays_d, target_img = batch
                i_batch += self.config.training.batch_size
                
                # Shuffle after one epoch
                if i_batch >= rays_rgb.shape[0]:
                    rays_rgb = rays_rgb[torch.randperm(rays_rgb.shape[0])]
                    i_batch = 0
            
            target_img = target_img.reshape([-1, 3])
            
            # Training step
            loss, rgb_predicted = self.train_step(rays_o, rays_d, target_img)
            psnr = -10. * torch.log10(torch.tensor(loss))
            train_psnrs.append(psnr.item())
            
            # Check for numerical issues
            if torch.isnan(torch.tensor(loss)):
                print(f"! [Numerical Alert] Loss contains NaN at iteration {i}")
                return False, train_psnrs, val_psnrs
            
            # Validation
            if i % self.config.training.display_rate == 0:
                val_psnr, rgb_pred, outputs = self.validate(
                    testimg, testpose,
                    testimg.shape[0], testimg.shape[1]
                )
                
                val_psnrs.append(val_psnr)
                iternums.append(i)
                
                print(f"\nIteration {i}: Loss = {loss:.6f}, "
                      f"Train PSNR = {psnr:.2f}, Val PSNR = {val_psnr:.2f}")
                
                # Plot results
                self._plot_results(
                    i, rgb_pred, testimg, 
                    train_psnrs, val_psnrs, iternums,
                    outputs
                )
            
            # Early stopping checks
            if i == self.config.training.warmup_iters - 1:
                if val_psnrs[-1] < self.config.training.warmup_min_fitness:
                    print(f'Val PSNR {val_psnrs[-1]:.2f} below warmup_min_fitness '
                          f'{self.config.training.warmup_min_fitness}. Stopping...')
                    return False, train_psnrs, val_psnrs
            elif i < self.config.training.warmup_iters:
                if self.warmup_stopper(i, psnr):
                    print(f'Train PSNR flatlined at {psnr:.2f} for '
                          f'{self.warmup_stopper.patience} iters. Stopping...')
                    return False, train_psnrs, val_psnrs
        
        return True, train_psnrs, val_psnrs
    
    def _plot_results(
        self, 
        iteration: int,
        rgb_predicted: torch.Tensor,
        testimg: torch.Tensor,
        train_psnrs: list,
        val_psnrs: list,
        iternums: list,
        outputs: dict
    ):
        """Plot training results."""
        height, width = testimg.shape[:2]
        n_samples = self.config.sampling.n_samples
        
        fig, ax = plt.subplots(
            1, 4, figsize=(24, 4), 
            gridspec_kw={'width_ratios': [1, 1, 1, 3]}
        )
        
        # Predicted image
        ax[0].imshow(
            rgb_predicted.reshape([height, width, 3]).detach().cpu().numpy()
        )
        ax[0].set_title(f'Iteration: {iteration}')
        
        # Target image
        ax[1].imshow(testimg.detach().cpu().numpy())
        ax[1].set_title('Target')
        
        # PSNR plot
        ax[2].plot(range(0, iteration + 1), train_psnrs, 'r')
        ax[2].plot(iternums, val_psnrs, 'b')
        ax[2].set_title('PSNR (train=red, val=blue)')
        
        # Sample visualization
        z_vals_strat = outputs['z_vals_stratified'].view((-1, n_samples))
        z_sample_strat = z_vals_strat[z_vals_strat.shape[0] // 2].detach().cpu().numpy()
        
        if 'z_vals_hierarchical' in outputs:
            n_samples_h = self.config.hierarchical_sampling.n_samples_hierarchical
            z_vals_hierarch = outputs['z_vals_hierarchical'].view((-1, n_samples_h))
            z_sample_hierarch = z_vals_hierarch[z_vals_hierarch.shape[0] // 2].detach().cpu().numpy()
        else:
            z_sample_hierarch = None
        
        plot_samples(z_sample_strat, z_sample_hierarch, ax=ax[3])
        ax[3].margins(0)
        
        plt.tight_layout()
        plt.show()
    
    def save_models(self, coarse_path: str, fine_path: Optional[str] = None):
        """
        Save trained models.
        
        Args:
            coarse_path: Path to save coarse model
            fine_path: Optional path to save fine model
        """
        torch.save(self.coarse_model.state_dict(), coarse_path)
        print(f"Coarse model saved to {coarse_path}")
        
        if self.fine_model is not None and fine_path is not None:
            torch.save(self.fine_model.state_dict(), fine_path)
            print(f"Fine model saved to {fine_path}")
