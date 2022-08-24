"""
Positional encoder for NeRF.
"""
import torch
from torch import nn
from .config import EncoderConfig


class PositionalEncoder(nn.Module):
    """
    Sine-cosine positional encoder for input points.
    """
    
    def __init__(self, config: EncoderConfig):
        """
        Initialize positional encoder.
        
        Args:
            config: EncoderConfig object
        """
        super().__init__()
        self.config = config
        self.d_input = config.d_input
        self.n_freqs = config.n_freqs
        self.log_space = config.log_space
        self.d_output = config.d_input * (1 + 2 * config.n_freqs)
        
        # Create embedding functions
        self.embed_fns = [lambda x: x]
        
        # Define frequencies in either linear or log scale
        if self.log_space:
            freq_bands = 2. ** torch.linspace(0., self.n_freqs - 1, self.n_freqs)
        else:
            freq_bands = torch.linspace(
                2. ** 0., 
                2. ** (self.n_freqs - 1), 
                self.n_freqs
            )
        
        # Alternate sin and cos
        for freq in freq_bands:
            self.embed_fns.append(lambda x, freq=freq: torch.sin(x * freq))
            self.embed_fns.append(lambda x, freq=freq: torch.cos(x * freq))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply positional encoding to input.
        
        Args:
            x: Input tensor [..., d_input]
            
        Returns:
            Encoded tensor [..., d_output]
        """
        return torch.concat([fn(x) for fn in self.embed_fns], dim=-1)
