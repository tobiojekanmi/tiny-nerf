"""
Configuration dataclasses for NeRF implementation.
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional


@dataclass
class CameraConfig:
    """Configuration for camera parameters."""
    height: int
    width: int
    focal_length: float
    near: float = 2.0
    far: float = 6.0


@dataclass
class EncoderConfig:
    """Configuration for positional encoding."""
    d_input: int = 3
    n_freqs: int = 10
    log_space: bool = True


@dataclass
class ModelConfig:
    """Configuration for NeRF model."""
    d_input: int
    n_layers: int = 8
    d_filter: int = 256
    skip: Tuple[int, ...] = (4,)
    d_viewdirs: Optional[int] = None


@dataclass
class SamplingConfig:
    """Configuration for stratified sampling."""
    n_samples: int = 64
    perturb: bool = True
    inverse_depth: bool = False


@dataclass
class HierarchicalSamplingConfig:
    """Configuration for hierarchical sampling."""
    n_samples_hierarchical: int = 64
    perturb: bool = False


@dataclass
class RenderConfig:
    """Configuration for volume rendering."""
    raw_noise_std: float = 0.0
    white_bkgd: bool = False


@dataclass
class TrainingConfig:
    """Configuration for training."""
    n_iters: int = 10000
    batch_size: int = 2**14
    one_image_per_step: bool = True
    chunksize: int = 2**14
    center_crop: bool = True
    center_crop_iters: int = 50
    display_rate: int = 25
    lr: float = 5e-4
    
    # Early stopping
    warmup_iters: int = 100
    warmup_min_fitness: float = 10.0
    n_restarts: int = 10
    early_stopping_patience: int = 50
    early_stopping_margin: float = 1e-4


@dataclass
class NeRFConfig:
    """Complete NeRF configuration."""
    # Camera
    camera: CameraConfig
    
    # Encoders
    encoder: EncoderConfig
    viewdirs_encoder: Optional[EncoderConfig] = None
    
    # Model
    coarse_model: ModelConfig = field(default_factory=lambda: ModelConfig(
        d_input=63,  # Will be set based on encoder
        n_layers=2,
        d_filter=128,
        skip=[]
    ))
    use_fine_model: bool = True
    fine_model: Optional[ModelConfig] = field(default_factory=lambda: ModelConfig(
        d_input=63,  # Will be set based on encoder
        n_layers=6,
        d_filter=128,
        skip=[]
    ))
    
    # Sampling
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    hierarchical_sampling: Optional[HierarchicalSamplingConfig] = field(
        default_factory=HierarchicalSamplingConfig
    )
    
    # Rendering
    rendering: RenderConfig = field(default_factory=RenderConfig)
    
    # Training
    training: TrainingConfig = field(default_factory=TrainingConfig)
    
    def __post_init__(self):
        """Update model configs based on encoder settings."""
        # Calculate encoder output dimension
        encoder_d_output = self.encoder.d_input * (1 + 2 * self.encoder.n_freqs)
        self.coarse_model.d_input = encoder_d_output
        
        if self.use_fine_model and self.fine_model is not None:
            self.fine_model.d_input = encoder_d_output
        
        # Set viewdirs dimension in models
        if self.viewdirs_encoder is not None:
            viewdirs_d_output = self.viewdirs_encoder.d_input * (
                1 + 2 * self.viewdirs_encoder.n_freqs
            )
            self.coarse_model.d_viewdirs = viewdirs_d_output
            if self.use_fine_model and self.fine_model is not None:
                self.fine_model.d_viewdirs = viewdirs_d_output
