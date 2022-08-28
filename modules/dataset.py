"""
Dataset loader for NeRF Lego data.
"""
import numpy as np
import torch
from typing import Tuple, Dict, Optional
from pathlib import Path


class LegoDataset:
    """
    Dataset loader for NeRF Lego data.
    """
    
    def __init__(
        self, 
        data_path: str,
        n_training: int = 100,
        testimg_idx: int = 101,
        device: torch.device = torch.device('cpu')
    ):
        """
        Initialize Lego dataset.
        
        Args:
            data_path: Path to the .npz data file
            n_training: Number of training images
            testimg_idx: Index of test image
            device: torch device
        """
        self.data_path = Path(data_path)
        self.n_training = n_training
        self.testimg_idx = testimg_idx
        self.device = device
        
        # Load data
        self._load_data()
    
    def _load_data(self):
        """Load data from npz file."""
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        data = np.load(self.data_path)
        
        # Extract data
        all_images = data['images']
        all_poses = data['poses']
        focal = data['focal']
        
        # Convert to torch tensors
        self.images = torch.from_numpy(all_images[:self.n_training]).to(self.device)
        self.poses = torch.from_numpy(all_poses).to(self.device)
        self.focal = torch.from_numpy(focal).to(self.device)
        
        # Test image and pose
        self.testimg = torch.from_numpy(all_images[self.testimg_idx]).to(self.device)
        self.testpose = torch.from_numpy(all_poses[self.testimg_idx]).to(self.device)
        
        # Get image dimensions
        self.height, self.width = self.images.shape[1:3]
        
        print(f'Loaded {len(self.images)} training images')
        print(f'Image shape: {self.images.shape}')
        print(f'Poses shape: {self.poses.shape}')
        print(f'Focal length: {self.focal.item()}')
    
    def get_training_data(self) -> Dict[str, torch.Tensor]:
        """
        Get training data.
        
        Returns:
            Dictionary with training images and poses
        """
        return {
            'images': self.images,
            'poses': self.poses[:self.n_training],
            'focal': self.focal,
            'height': self.height,
            'width': self.width
        }
    
    def get_test_data(self) -> Dict[str, torch.Tensor]:
        """
        Get test data.
        
        Returns:
            Dictionary with test image and pose
        """
        return {
            'image': self.testimg,
            'pose': self.testpose,
            'focal': self.focal,
            'height': self.height,
            'width': self.width
        }
    
    def shuffle_rays(self) -> torch.Tensor:
        """
        Shuffle rays across all training images.
        
        Returns:
            Shuffled rays with RGB values [N, 3, 3] where each element is [rays_o, rays_d, rgb]
        """
        from .camera import Camera
        from .config import CameraConfig
        
        # Create camera
        camera_config = CameraConfig(
            height=self.height,
            width=self.width,
            focal_length=self.focal.item()
        )
        camera = Camera(camera_config, self.device)
        
        # Generate rays for all training images
        all_rays = []
        for pose in self.poses[:self.n_training]:
            rays_o, rays_d = camera.get_rays(pose)
            all_rays.append(torch.stack([rays_o, rays_d], 0))
        
        all_rays = torch.stack(all_rays, 0)
        
        # Combine with images
        rays_rgb = torch.cat([all_rays, self.images[:, None]], 1)
        rays_rgb = torch.permute(rays_rgb, [0, 2, 3, 1, 4])
        rays_rgb = rays_rgb.reshape([-1, 3, 3])
        rays_rgb = rays_rgb.type(torch.float32)
        rays_rgb = rays_rgb[torch.randperm(rays_rgb.shape[0])]
        
        return rays_rgb
    
    @staticmethod
    def download_data(save_path: str = './tiny_nerf_data.npz'):
        """
        Download the Lego dataset if not present.
        
        Args:
            save_path: Path to save the data file
        """
        import urllib.request
        
        save_path = Path(save_path)
        if save_path.exists():
            print(f"Data already exists at {save_path}")
            return
        
        url = 'http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/tiny_nerf_data.npz'
        print(f"Downloading data from {url}...")
        urllib.request.urlretrieve(url, save_path)
        print(f"Data downloaded to {save_path}")
