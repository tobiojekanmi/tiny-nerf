"""
Volume rendering functions for NeRF.
"""
import torch
from torch import nn
from typing import Tuple, Dict, List, Callable, Optional
from .config import RenderConfig
from .model import NeRF
from .encoder import PositionalEncoder


class VolumeRenderer:
    """
    Volume renderer for NeRF.
    """
    
    def __init__(self, config: RenderConfig, device: torch.device):
        """
        Initialize volume renderer.
        
        Args:
            config: RenderConfig object
            device: torch device
        """
        self.config = config
        self.device = device
    
    def cumprod_exclusive(self, tensor: torch.Tensor) -> torch.Tensor:
        """
        Mimick functionality of tf.math.cumprod(..., exclusive=True).
        
        Args:
            tensor: Input tensor
            
        Returns:
            Cumulative product with exclusive mode
        """
        # Compute regular cumprod first
        cumprod = torch.cumprod(tensor, -1)
        # Roll the elements along dimension by 1 element
        cumprod = torch.roll(cumprod, 1, -1)
        # Replace the first element by "1"
        cumprod[..., 0] = 1.
        return cumprod
    
    def raw2outputs(
        self,
        raw: torch.Tensor,
        z_vals: torch.Tensor,
        rays_d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert raw NeRF output into RGB and other maps.
        
        Args:
            raw: Raw network output [N, n_samples, 4]
            z_vals: Depth values [N, n_samples]
            rays_d: Ray directions [N, 3]
            
        Returns:
            rgb_map: RGB map [N, 3]
            depth_map: Depth map [N]
            acc_map: Accumulated weights map [N]
            weights: Weights [N, n_samples]
        """
        # Difference between consecutive elements of z_vals
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        dists = torch.cat([dists, 1e10 * torch.ones_like(dists[..., :1])], dim=-1)
        
        # Multiply each distance by the norm of its corresponding direction ray
        dists = dists * torch.norm(rays_d[..., None, :], dim=-1)
        
        # Add noise to model's predictions for density
        noise = 0.
        if self.config.raw_noise_std > 0.:
            noise = torch.randn(raw[..., 3].shape, device=self.device) * self.config.raw_noise_std
        
        # Predict density of each sample along each ray
        alpha = 1.0 - torch.exp(-nn.functional.relu(raw[..., 3] + noise) * dists)
        
        # Compute weight for RGB of each sample along each ray
        weights = alpha * self.cumprod_exclusive(1. - alpha + 1e-10)
        
        # Compute weighted RGB map
        rgb = torch.sigmoid(raw[..., :3])
        rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
        
        # Estimated depth map is predicted distance
        depth_map = torch.sum(weights * z_vals, dim=-1)
        
        # Disparity map is inverse depth
        disp_map = 1. / torch.max(
            1e-10 * torch.ones_like(depth_map),
            depth_map / torch.sum(weights, -1)
        )
        
        # Sum of weights along each ray
        acc_map = torch.sum(weights, dim=-1)
        
        # To composite onto a white background
        if self.config.white_bkgd:
            rgb_map = rgb_map + (1. - acc_map[..., None])
        
        return rgb_map, depth_map, acc_map, weights


class NeRFRenderer:
    """
    Complete NeRF rendering pipeline.
    """
    
    def __init__(
        self,
        coarse_model: NeRF,
        encoder: PositionalEncoder,
        volume_renderer: VolumeRenderer,
        fine_model: Optional[NeRF] = None,
        viewdirs_encoder: Optional[PositionalEncoder] = None,
        device: torch.device = torch.device('cpu')
    ):
        """
        Initialize NeRF renderer.
        
        Args:
            coarse_model: Coarse NeRF model
            encoder: Positional encoder for positions
            volume_renderer: Volume renderer
            fine_model: Optional fine NeRF model
            viewdirs_encoder: Optional encoder for view directions
            device: torch device
        """
        self.coarse_model = coarse_model
        self.fine_model = fine_model
        self.encoder = encoder
        self.viewdirs_encoder = viewdirs_encoder
        self.volume_renderer = volume_renderer
        self.device = device
    
    def get_chunks(
        self, 
        inputs: torch.Tensor, 
        chunksize: int = 2**15
    ) -> List[torch.Tensor]:
        """Divide an input into chunks."""
        return [inputs[i:i + chunksize] for i in range(0, inputs.shape[0], chunksize)]
    
    def prepare_chunks(
        self,
        points: torch.Tensor,
        encoding_function: Callable[[torch.Tensor], torch.Tensor],
        chunksize: int = 2**15
    ) -> List[torch.Tensor]:
        """Encode and chunkify points to prepare for NeRF model."""
        points = points.reshape((-1, 3))
        points = encoding_function(points)
        points = self.get_chunks(points, chunksize=chunksize)
        return points
    
    def prepare_viewdirs_chunks(
        self,
        points: torch.Tensor,
        rays_d: torch.Tensor,
        encoding_function: Callable[[torch.Tensor], torch.Tensor],
        chunksize: int = 2**15
    ) -> List[torch.Tensor]:
        """Encode and chunkify viewdirs to prepare for NeRF model."""
        # Prepare the viewdirs
        viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        viewdirs = viewdirs[:, None, ...].expand(points.shape).reshape((-1, 3))
        viewdirs = encoding_function(viewdirs)
        viewdirs = self.get_chunks(viewdirs, chunksize=chunksize)
        return viewdirs
    
    def render(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        near: float,
        far: float,
        sampler,  # RaySampler instance
        chunksize: int = 2**15,
        hierarchical: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Perform complete rendering pass.
        
        Args:
            rays_o: Ray origins [N, 3]
            rays_d: Ray directions [N, 3]
            near: Near clipping plane
            far: Far clipping plane
            sampler: RaySampler instance
            chunksize: Size of chunks for processing
            hierarchical: Whether to use hierarchical sampling
            
        Returns:
            Dictionary of outputs including rgb_map, depth_map, etc.
        """
        # Stratified sampling
        query_points, z_vals = sampler.sample_stratified(rays_o, rays_d, near, far)
        
        # Prepare batches
        batches = self.prepare_chunks(query_points, self.encoder, chunksize=chunksize)
        
        if self.viewdirs_encoder is not None:
            batches_viewdirs = self.prepare_viewdirs_chunks(
                query_points, rays_d, self.viewdirs_encoder, chunksize=chunksize
            )
        else:
            batches_viewdirs = [None] * len(batches)
        
        # Coarse model pass
        predictions = []
        for batch, batch_viewdirs in zip(batches, batches_viewdirs):
            predictions.append(self.coarse_model(batch, viewdirs=batch_viewdirs))
        raw = torch.cat(predictions, dim=0)
        raw = raw.reshape(list(query_points.shape[:2]) + [raw.shape[-1]])
        
        # Volume rendering
        rgb_map, depth_map, acc_map, weights = self.volume_renderer.raw2outputs(
            raw, z_vals, rays_d
        )
        
        outputs = {
            'z_vals_stratified': z_vals,
            'rgb_map': rgb_map,
            'depth_map': depth_map,
            'acc_map': acc_map,
            'weights': weights
        }
        
        # Fine model pass with hierarchical sampling
        if hierarchical and self.fine_model is not None:
            # Save coarse outputs
            rgb_map_0, depth_map_0, acc_map_0 = rgb_map, depth_map, acc_map
            
            # Hierarchical sampling
            query_points, z_vals_combined, z_hierarch = sampler.sample_hierarchical(
                rays_o, rays_d, z_vals, weights
            )
            
            # Prepare inputs
            batches = self.prepare_chunks(query_points, self.encoder, chunksize=chunksize)
            
            if self.viewdirs_encoder is not None:
                batches_viewdirs = self.prepare_viewdirs_chunks(
                    query_points, rays_d, self.viewdirs_encoder, chunksize=chunksize
                )
            else:
                batches_viewdirs = [None] * len(batches)
            
            # Forward pass through fine model
            predictions = []
            for batch, batch_viewdirs in zip(batches, batches_viewdirs):
                predictions.append(self.fine_model(batch, viewdirs=batch_viewdirs))
            raw = torch.cat(predictions, dim=0)
            raw = raw.reshape(list(query_points.shape[:2]) + [raw.shape[-1]])
            
            # Volume rendering
            rgb_map, depth_map, acc_map, weights = self.volume_renderer.raw2outputs(
                raw, z_vals_combined, rays_d
            )
            
            # Update outputs
            outputs.update({
                'z_vals_hierarchical': z_hierarch,
                'rgb_map_0': rgb_map_0,
                'depth_map_0': depth_map_0,
                'acc_map_0': acc_map_0,
                'rgb_map': rgb_map,
                'depth_map': depth_map,
                'acc_map': acc_map,
                'weights': weights
            })
        
        return outputs
