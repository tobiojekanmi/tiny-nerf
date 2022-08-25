"""
NeRF model implementation.
"""
import torch
from torch import nn
from typing import Optional
from .config import ModelConfig


class NeRF(nn.Module):
    """
    Neural Radiance Fields model.
    """
    
    def __init__(self, config: ModelConfig):
        """
        Initialize NeRF model.
        
        Args:
            config: ModelConfig object
        """
        super().__init__()
        self.config = config
        self.d_input = config.d_input
        self.skip = config.skip
        self.act = nn.functional.relu
        self.d_viewdirs = config.d_viewdirs
        
        # Create model layers
        self.layers = nn.ModuleList(
            [nn.Linear(self.d_input, config.d_filter)] +
            [
                nn.Linear(config.d_filter + self.d_input, config.d_filter) 
                if i in config.skip 
                else nn.Linear(config.d_filter, config.d_filter) 
                for i in range(config.n_layers - 1)
            ]
        )
        
        # Bottleneck layers
        if self.d_viewdirs is not None:
            # If using viewdirs, split alpha and RGB
            self.alpha_out = nn.Linear(config.d_filter, 1)
            self.rgb_filters = nn.Linear(config.d_filter, config.d_filter)
            self.branch = nn.Linear(config.d_filter + self.d_viewdirs, config.d_filter // 2)
            self.output = nn.Linear(config.d_filter // 2, 3)
        else:
            # If no viewdirs, use simpler output
            self.output = nn.Linear(config.d_filter, 4)
    
    def forward(
        self, 
        x: torch.Tensor,
        viewdirs: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with optional view direction.
        
        Args:
            x: Encoded position inputs [..., d_input]
            viewdirs: Optional encoded view directions [..., d_viewdirs]
            
        Returns:
            Output tensor [..., 4] with RGB and density
        """
        # Cannot use viewdirs if instantiated with d_viewdirs = None
        if self.d_viewdirs is None and viewdirs is not None:
            raise ValueError('Cannot input viewdirs if d_viewdirs was not given.')
        
        # Apply forward pass up to bottleneck
        x_input = x
        for i, layer in enumerate(self.layers):
            x = self.act(layer(x))
            if i in self.skip:
                x = torch.cat([x, x_input], dim=-1)
        
        # Apply bottleneck
        if self.d_viewdirs is not None:
            # Split alpha from network output
            alpha = self.alpha_out(x)
            
            # Pass through bottleneck to get RGB
            x = self.rgb_filters(x)
            x = torch.concat([x, viewdirs], dim=-1)
            x = self.act(self.branch(x))
            x = self.output(x)
            
            # Concatenate alphas to output
            x = torch.concat([x, alpha], dim=-1)
        else:
            # Simple output
            x = self.output(x)
        
        return x
