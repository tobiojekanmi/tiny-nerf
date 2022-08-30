"""
Utility functions for NeRF training and rendering.
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional


class EarlyStopping:
    """
    Early stopping helper based on fitness criterion.
    """
    
    def __init__(self, patience: int = 30, margin: float = 1e-4):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of iterations to wait after fitness stops improving
            margin: Minimum improvement to be considered as progress
        """
        self.best_fitness = 0.0  # In our case PSNR
        self.best_iter = 0
        self.margin = margin
        self.patience = patience or float('inf')
    
    def __call__(self, iter: int, fitness: float) -> bool:
        """
        Check if criterion for stopping is met.
        
        Args:
            iter: Current iteration
            fitness: Current fitness value
            
        Returns:
            True if should stop, False otherwise
        """
        if (fitness - self.best_fitness) > self.margin:
            self.best_iter = iter
            self.best_fitness = fitness
        delta = iter - self.best_iter
        stop = delta >= self.patience
        return stop


def crop_center(img: torch.Tensor, frac: float = 0.5) -> torch.Tensor:
    """
    Crop center square from image.
    
    Args:
        img: Input image [H, W, C]
        frac: Fraction of image to keep
        
    Returns:
        Cropped image
    """
    h_offset = round(img.shape[0] * (frac / 2))
    w_offset = round(img.shape[1] * (frac / 2))
    return img[h_offset:-h_offset, w_offset:-w_offset]


def compute_psnr(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute Peak Signal-to-Noise Ratio.
    
    Args:
        prediction: Predicted values
        target: Target values
        
    Returns:
        PSNR value
    """
    mse = torch.nn.functional.mse_loss(prediction, target)
    psnr = -10. * torch.log10(mse)
    return psnr.item()


def plot_samples(
    z_vals: np.ndarray,
    z_hierarch: Optional[np.ndarray] = None,
    ax: Optional[plt.Axes] = None
) -> plt.Axes:
    """
    Plot stratified and (optional) hierarchical samples.
    
    Args:
        z_vals: Stratified sample depths
        z_hierarch: Optional hierarchical sample depths
        ax: Optional matplotlib axes
        
    Returns:
        Matplotlib axes
    """
    y_vals = 1 + np.zeros_like(z_vals)
    
    if ax is None:
        ax = plt.subplot()
    ax.plot(z_vals, y_vals, 'b-o')
    if z_hierarch is not None:
        y_hierarch = np.zeros_like(z_hierarch)
        ax.plot(z_hierarch, y_hierarch, 'r-o')
    ax.set_ylim([-1, 2])
    ax.set_title('Stratified Samples (blue) and Hierarchical Samples (red)')
    ax.axes.yaxis.set_visible(False)
    ax.grid(True)
    return ax


def save_checkpoint(
    coarse_model,
    fine_model,
    optimizer,
    epoch: int,
    train_psnrs: list,
    val_psnrs: list,
    filepath: str
):
    """
    Save training checkpoint.
    
    Args:
        coarse_model: Coarse NeRF model
        fine_model: Fine NeRF model (can be None)
        optimizer: Optimizer
        epoch: Current epoch
        train_psnrs: Training PSNR history
        val_psnrs: Validation PSNR history
        filepath: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'coarse_model_state_dict': coarse_model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_psnrs': train_psnrs,
        'val_psnrs': val_psnrs
    }
    
    if fine_model is not None:
        checkpoint['fine_model_state_dict'] = fine_model.state_dict()
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    filepath: str,
    coarse_model,
    fine_model=None,
    optimizer=None,
    device=torch.device('cpu')
):
    """
    Load training checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        coarse_model: Coarse NeRF model
        fine_model: Fine NeRF model (optional)
        optimizer: Optimizer (optional)
        device: Device to load to
        
    Returns:
        Dictionary with epoch, train_psnrs, val_psnrs
    """
    checkpoint = torch.load(filepath, map_location=device)
    
    coarse_model.load_state_dict(checkpoint['coarse_model_state_dict'])
    
    if fine_model is not None and 'fine_model_state_dict' in checkpoint:
        fine_model.load_state_dict(checkpoint['fine_model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {filepath}")
    
    return {
        'epoch': checkpoint['epoch'],
        'train_psnrs': checkpoint['train_psnrs'],
        'val_psnrs': checkpoint['val_psnrs']
    }
