"""
Camera class for ray generation.
"""
import torch
from typing import Tuple, Optional
from .config import CameraConfig


class Camera:
    """
    Camera class for generating rays through pixels.
    """
    
    def __init__(self, config: CameraConfig, device: torch.device):
        """
        Initialize camera with configuration.
        
        Args:
            config: CameraConfig object
            device: torch device for computation
        """
        self.config = config
        self.device = device
        
    def get_rays(
        self, 
        c2w: torch.Tensor,
        height: Optional[int] = None,
        width: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Find origin and direction of rays through every pixel and camera origin.
        
        Args:
            c2w: Camera-to-world transformation matrix (4x4)
            height: Optional height override
            width: Optional width override
            
        Returns:
            rays_o: Ray origins [H, W, 3]
            rays_d: Ray directions [H, W, 3]
        """
        h = height if height is not None else self.config.height
        w = width if width is not None else self.config.width
        
        # Apply pinhole camera model to gather directions at each pixel
        i, j = torch.meshgrid(
            torch.arange(w, dtype=torch.float32, device=self.device),
            torch.arange(h, dtype=torch.float32, device=self.device),
            indexing='ij'
        )
        i, j = i.transpose(-1, -2), j.transpose(-1, -2)
        
        directions = torch.stack([
            (i - w * 0.5) / self.config.focal_length,
            -(j - h * 0.5) / self.config.focal_length,
            -torch.ones_like(i)
        ], dim=-1)
        
        # Apply camera pose to directions
        rays_d = torch.sum(
            directions[..., None, :] * c2w[:3, :3], 
            dim=-1
        )
        
        # Origin is same for all directions (the optical center)
        rays_o = c2w[:3, -1].expand(rays_d.shape)
        
        return rays_o, rays_d
    
    @property
    def near(self) -> float:
        """Get near clipping plane distance."""
        return self.config.near
    
    @property
    def far(self) -> float:
        """Get far clipping plane distance."""
        return self.config.far
