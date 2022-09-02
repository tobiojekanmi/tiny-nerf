#!/usr/bin/env python3
"""
Rendering script for NeRF.

Usage:
    python render.py --model_path ./outputs --data_path tiny_nerf_data.npz --output_path ./render_output.png
"""
import argparse
import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from modules import (
    NeRFConfig,
    CameraConfig,
    EncoderConfig,
    ModelConfig,
    SamplingConfig,
    HierarchicalSamplingConfig,
    RenderConfig,
    LegoDataset,
    Camera,
    PositionalEncoder,
    NeRF,
    RaySampler,
    VolumeRenderer,
    NeRFRenderer
)


def load_models(
    model_dir: Path,
    config: NeRFConfig,
    device: torch.device
):
    """
    Load trained models.
    
    Args:
        model_dir: Directory containing model files
        config: NeRF configuration
        device: torch device
        
    Returns:
        coarse_model, fine_model
    """
    # Initialize models
    coarse_model = NeRF(config.coarse_model).to(device)
    coarse_path = model_dir / 'nerf_coarse.pt'
    
    if coarse_path.exists():
        coarse_model.load_state_dict(torch.load(coarse_path, map_location=device))
        print(f"Loaded coarse model from {coarse_path}")
    else:
        raise FileNotFoundError(f"Coarse model not found at {coarse_path}")
    
    fine_model = None
    if config.use_fine_model and config.fine_model is not None:
        fine_model = NeRF(config.fine_model).to(device)
        fine_path = model_dir / 'nerf_fine.pt'
        
        if fine_path.exists():
            fine_model.load_state_dict(torch.load(fine_path, map_location=device))
            print(f"Loaded fine model from {fine_path}")
        else:
            print(f"Warning: Fine model not found at {fine_path}")
            fine_model = None
    
    return coarse_model, fine_model


def create_default_config(dataset: LegoDataset) -> NeRFConfig:
    """Create default NeRF configuration."""
    camera_config = CameraConfig(
        height=dataset.height,
        width=dataset.width,
        focal_length=dataset.focal.item(),
        near=2.0,
        far=6.0
    )
    
    encoder_config = EncoderConfig(d_input=3, n_freqs=10, log_space=True)
    viewdirs_encoder_config = EncoderConfig(d_input=3, n_freqs=4, log_space=True)
    
    coarse_model_config = ModelConfig(
        d_input=63, n_layers=2, d_filter=128, skip=[], d_viewdirs=27
    )
    
    fine_model_config = ModelConfig(
        d_input=63, n_layers=6, d_filter=128, skip=[], d_viewdirs=27
    )
    
    sampling_config = SamplingConfig(n_samples=64, perturb=True, inverse_depth=False)
    hierarchical_sampling_config = HierarchicalSamplingConfig(
        n_samples_hierarchical=64, perturb=False
    )
    
    render_config = RenderConfig(raw_noise_std=0.0, white_bkgd=False)
    
    config = NeRFConfig(
        camera=camera_config,
        encoder=encoder_config,
        viewdirs_encoder=viewdirs_encoder_config,
        coarse_model=coarse_model_config,
        use_fine_model=True,
        fine_model=fine_model_config,
        sampling=sampling_config,
        hierarchical_sampling=hierarchical_sampling_config,
        rendering=render_config
    )
    
    return config


def render_view(
    renderer: NeRFRenderer,
    camera: Camera,
    sampler: RaySampler,
    pose: torch.Tensor,
    height: int,
    width: int,
    chunksize: int = 2**14
) -> np.ndarray:
    """
    Render a view from a given pose.
    
    Args:
        renderer: NeRF renderer
        camera: Camera object
        sampler: Ray sampler
        pose: Camera pose [4, 4]
        height: Image height
        width: Image width
        chunksize: Chunk size for processing
        
    Returns:
        Rendered image as numpy array [H, W, 3]
    """
    # Get rays
    rays_o, rays_d = camera.get_rays(pose, height, width)
    rays_o = rays_o.reshape([-1, 3])
    rays_d = rays_d.reshape([-1, 3])
    
    # Render
    with torch.no_grad():
        outputs = renderer.render(
            rays_o, rays_d,
            camera.near, camera.far,
            sampler,
            chunksize=chunksize,
            hierarchical=renderer.fine_model is not None
        )
    
    # Get RGB map
    rgb_map = outputs['rgb_map']
    rgb_image = rgb_map.reshape([height, width, 3]).cpu().numpy()
    
    return rgb_image


def main():
    parser = argparse.ArgumentParser(description='Render views using trained NeRF')
    parser.add_argument(
        '--model_path',
        type=str,
        default='./outputs',
        help='Directory containing trained models'
    )
    parser.add_argument(
        '--data_path',
        type=str,
        default='tiny_nerf_data.npz',
        help='Path to the Lego dataset .npz file'
    )
    parser.add_argument(
        '--output_path',
        type=str,
        default='./rendered_view.png',
        help='Path to save rendered image'
    )
    parser.add_argument(
        '--pose_idx',
        type=int,
        default=101,
        help='Index of pose to render (default: test image pose)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for rendering (cuda or cpu)'
    )
    parser.add_argument(
        '--chunksize',
        type=int,
        default=2**14,
        help='Chunk size for rendering'
    )
    parser.add_argument(
        '--compare_target',
        action='store_true',
        help='Show comparison with target image if available'
    )
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading dataset from {args.data_path}...")
    dataset = LegoDataset(args.data_path, device=device)
    
    # Create config
    print("Creating configuration...")
    config = create_default_config(dataset)
    
    # Load models
    print("Loading models...")
    model_dir = Path(args.model_path)
    coarse_model, fine_model = load_models(model_dir, config, device)
    
    # Set models to eval mode
    coarse_model.eval()
    if fine_model is not None:
        fine_model.eval()
    
    # Initialize components
    print("Initializing renderer...")
    encoder = PositionalEncoder(config.encoder).to(device)
    viewdirs_encoder = PositionalEncoder(config.viewdirs_encoder).to(device)
    camera = Camera(config.camera, device)
    sampler = RaySampler(
        config.sampling, 
        config.hierarchical_sampling, 
        device
    )
    volume_renderer = VolumeRenderer(config.rendering, device)
    renderer = NeRFRenderer(
        coarse_model,
        encoder,
        volume_renderer,
        fine_model,
        viewdirs_encoder,
        device
    )
    
    # Get pose
    test_data = dataset.get_test_data()
    pose = test_data['pose']
    height = test_data['height']
    width = test_data['width']
    
    # Render
    print(f"\nRendering view from pose index {args.pose_idx}...")
    rendered_image = render_view(
        renderer, camera, sampler, pose,
        height, width, args.chunksize
    )
    
    # Save rendered image
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    if args.compare_target:
        # Show comparison
        target_image = test_data['image'].cpu().numpy()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(rendered_image)
        axes[0].set_title('Rendered')
        axes[0].axis('off')
        
        axes[1].imshow(target_image)
        axes[1].set_title('Target')
        axes[1].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Comparison saved to {output_path}")
    else:
        plt.figure(figsize=(8, 8))
        plt.imshow(rendered_image)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Rendered image saved to {output_path}")
    
    print("\nDone!")


if __name__ == '__main__':
    main()
