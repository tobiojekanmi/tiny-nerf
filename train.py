#!/usr/bin/env python3
"""
Training script for NeRF on Lego dataset.

Usage:
    python train.py --data_path tiny_nerf_data.npz --output_dir ./outputs
"""
import argparse
import torch
from pathlib import Path

from modules import (
    NeRFConfig,
    CameraConfig,
    EncoderConfig,
    ModelConfig,
    SamplingConfig,
    HierarchicalSamplingConfig,
    RenderConfig,
    TrainingConfig,
    LegoDataset,
    NeRFTrainer
)


def create_default_config(dataset: LegoDataset) -> NeRFConfig:
    """
    Create default NeRF configuration.
    
    Args:
        dataset: Dataset object to get camera parameters from
        
    Returns:
        NeRFConfig object
    """
    # Camera config
    camera_config = CameraConfig(
        height=dataset.height,
        width=dataset.width,
        focal_length=dataset.focal.item(),
        near=2.0,
        far=6.0
    )
    
    # Encoder configs
    encoder_config = EncoderConfig(
        d_input=3,
        n_freqs=10,
        log_space=True
    )
    
    viewdirs_encoder_config = EncoderConfig(
        d_input=3,
        n_freqs=4,
        log_space=True
    )
    
    # Model configs
    coarse_model_config = ModelConfig(
        d_input=63,  # Will be set automatically
        n_layers=2,
        d_filter=128,
        skip=[],
        d_viewdirs=27  # Will be set automatically
    )
    
    fine_model_config = ModelConfig(
        d_input=63,  # Will be set automatically
        n_layers=6,
        d_filter=128,
        skip=[],
        d_viewdirs=27  # Will be set automatically
    )
    
    # Sampling configs
    sampling_config = SamplingConfig(
        n_samples=64,
        perturb=True,
        inverse_depth=False
    )
    
    hierarchical_sampling_config = HierarchicalSamplingConfig(
        n_samples_hierarchical=64,
        perturb=False
    )
    
    # Render config
    render_config = RenderConfig(
        raw_noise_std=0.0,
        white_bkgd=False
    )
    
    # Training config
    training_config = TrainingConfig(
        n_iters=10000,
        batch_size=2**14,
        one_image_per_step=True,
        chunksize=2**14,
        center_crop=True,
        center_crop_iters=50,
        display_rate=25,
        lr=5e-4,
        warmup_iters=100,
        warmup_min_fitness=10.0,
        n_restarts=10,
        early_stopping_patience=50,
        early_stopping_margin=1e-4
    )
    
    # Complete config
    config = NeRFConfig(
        camera=camera_config,
        encoder=encoder_config,
        viewdirs_encoder=viewdirs_encoder_config,
        coarse_model=coarse_model_config,
        use_fine_model=True,
        fine_model=fine_model_config,
        sampling=sampling_config,
        hierarchical_sampling=hierarchical_sampling_config,
        rendering=render_config,
        training=training_config
    )
    
    return config


def main():
    parser = argparse.ArgumentParser(description='Train NeRF on Lego dataset')
    parser.add_argument(
        '--data_path',
        type=str,
        default='tiny_nerf_data.npz',
        help='Path to the Lego dataset .npz file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./outputs',
        help='Directory to save outputs'
    )
    parser.add_argument(
        '--n_training',
        type=int,
        default=100,
        help='Number of training images'
    )
    parser.add_argument(
        '--testimg_idx',
        type=int,
        default=101,
        help='Index of test image'
    )
    parser.add_argument(
        '--n_iters',
        type=int,
        default=10000,
        help='Number of training iterations'
    )
    parser.add_argument(
        '--n_restarts',
        type=int,
        default=10,
        help='Number of training restarts if training stalls'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to use for training (cuda or cpu)'
    )
    parser.add_argument(
        '--download',
        action='store_true',
        help='Download dataset if not present'
    )
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download data if requested
    if args.download:
        LegoDataset.download_data(args.data_path)
    
    # Set device
    device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load dataset
    print(f"\nLoading dataset from {args.data_path}...")
    dataset = LegoDataset(
        args.data_path,
        n_training=args.n_training,
        testimg_idx=args.testimg_idx,
        device=device
    )
    
    # Create config
    print("\nCreating NeRF configuration...")
    config = create_default_config(dataset)
    config.training.n_iters = args.n_iters
    config.training.n_restarts = args.n_restarts
    
    # Training loop with restarts
    print("\nStarting training...")
    for restart in range(args.n_restarts):
        print(f"\n{'='*60}")
        print(f"Training attempt {restart + 1}/{args.n_restarts}")
        print(f"{'='*60}")
        
        # Initialize trainer
        trainer = NeRFTrainer(config, dataset, device)
        
        # Train
        success, train_psnrs, val_psnrs = trainer.train()
        
        # Check if training was successful
        if success and val_psnrs[-1] >= config.training.warmup_min_fitness:
            print('\n' + '='*60)
            print('Training successful!')
            print(f'Final validation PSNR: {val_psnrs[-1]:.2f}')
            print('='*60)
            
            # Save models
            coarse_path = output_dir / 'nerf_coarse.pt'
            fine_path = output_dir / 'nerf_fine.pt'
            trainer.save_models(str(coarse_path), str(fine_path))
            
            # Save training history
            history_path = output_dir / 'training_history.pt'
            torch.save({
                'train_psnrs': train_psnrs,
                'val_psnrs': val_psnrs
            }, history_path)
            print(f"Training history saved to {history_path}")
            
            break
        else:
            print(f'\nTraining attempt {restart + 1} failed. Restarting...')
    else:
        print('\n' + '='*60)
        print('Training failed after all restarts.')
        print('='*60)
    
    print('\nDone!')


if __name__ == '__main__':
    main()
