## Commit Order and Messages

```bash
# 1. Project initialization
git init
git add .gitignore README.md
git commit -m "chore: initialize NeRF implementation project

- Add .gitignore for Python projects
- Add initial README with project overview
- Set up project structure"

# 2. Dependencies
git add requirements.txt
git commit -m "chore: add project dependencies

- Add torch>=2.0.0 for neural network implementation
- Add numpy>=1.24.0 for numerical operations
- Add matplotlib>=3.7.0 for visualization
- Add tqdm>=4.65.0 for progress bars"

# 3. Configuration foundation
git add modules/__init__.py modules/config.py
git commit -m "feat: add configuration dataclass system

- Implement CameraConfig for camera parameters
- Implement EncoderConfig for positional encoding settings
- Implement ModelConfig for NeRF architecture
- Implement SamplingConfig for ray sampling parameters
- Implement HierarchicalSamplingConfig for fine sampling
- Implement RenderConfig for volume rendering options
- Implement TrainingConfig for training hyperparameters
- Implement NeRFConfig as complete system configuration
- Add __post_init__ to auto-calculate derived parameters
- Add type hints for all configuration fields"

# 4. Camera module
git add modules/camera.py
git commit -m "feat: implement Camera class for ray generation

- Add Camera class using pinhole camera model
- Implement get_rays() method for generating ray origins and directions
- Support custom height/width overrides
- Add near/far plane properties
- Follow camera-to-world transformation conventions"

# 5. Positional encoder
git add modules/encoder.py
git commit -m "feat: implement PositionalEncoder for frequency mapping

- Add PositionalEncoder as nn.Module
- Support both linear and log-spaced frequency bands
- Implement sine-cosine positional encoding
- Calculate output dimension automatically
- Match original NeRF paper implementation"

# 6. NeRF model
git add modules/model.py
git commit -m "feat: implement NeRF neural network model

- Add NeRF class as nn.Module
- Support configurable depth and width
- Implement skip connections at specified layers
- Add optional view-direction conditioning
- Support both simple and view-dependent architectures
- Use ReLU activation throughout"

# 7. Sampling module
git add modules/sampling.py
git commit -m "feat: implement ray sampling strategies

- Add RaySampler class for point sampling
- Implement stratified sampling along rays
- Implement hierarchical importance sampling
- Support both uniform and perturbed sampling
- Add inverse depth sampling option
- Implement PDF-based inverse transform sampling"

# 8. Volume rendering
git add modules/rendering.py
git commit -m "feat: implement volume rendering pipeline

- Add VolumeRenderer for raw output conversion
- Implement cumprod_exclusive for transmittance
- Implement raw2outputs for RGB/depth/accumulation maps
- Add NeRFRenderer for complete rendering pipeline
- Support chunked processing for memory efficiency
- Implement coarse-to-fine rendering with hierarchical sampling
- Add optional noise for density regularization"

# 9. Dataset loader
git add modules/dataset.py
git commit -m "feat: add LegoDataset loader for NeRF data

- Implement LegoDataset class for .npz format
- Add training/test split support
- Implement ray shuffling for batched training
- Add automatic data download utility
- Support configurable test image selection
- Provide convenient data access methods"

# 10. Update module exports
git add modules/__init__.py
git commit -m "chore: update module exports

- Export all configuration classes
- Export core components (Camera, Encoder, Model, etc.)
- Export utilities and helpers
- Add __all__ for explicit public API"

# 11. Utility functions
git add modules/utils.py
git commit -m "feat: add training utilities

- Implement EarlyStopping for convergence detection
- Add crop_center for image preprocessing
- Add compute_psnr for quality metrics
- Implement plot_samples for visualization
- Add checkpoint save/load functions
- Include model state and training history"

# 12. Trainer implementation
git add modules/trainer.py
git commit -m "feat: implement NeRFTrainer for training orchestration

- Add NeRFTrainer class for complete training pipeline
- Implement training loop with validation
- Add progress visualization during training
- Support both one-image-per-step and batched training
- Implement early stopping with automatic restarts
- Add center crop for initial training iterations
- Include numerical stability checks
- Support model checkpointing"

# 13. Training script
git add train.py
git commit -m "feat: add command-line training interface

- Implement train.py as CLI entry point
- Add argument parser for configuration
- Support data download option
- Implement training restart logic
- Add automatic model saving
- Save training history for analysis
- Provide detailed progress logging"

# 14. Rendering script
git add render.py
git commit -m "feat: add rendering interface for novel views

- Implement render.py for view synthesis
- Support loading trained models
- Add comparison visualization option
- Enable custom pose rendering
- Support configurable chunk size
- Provide both single and comparison outputs"

# 15. Example usage
git add example_usage.py
git commit -m "docs: add programmatic usage examples

- Add basic training example
- Add custom component usage example
- Add configuration variants example
- Demonstrate component composition
- Show forward pass testing
- Include parameter counting utilities"

# 16. Testing suite
git add test_implementation.py
git commit -m "test: add comprehensive unit tests

- Add test for Camera ray generation
- Add test for PositionalEncoder
- Add test for NeRF model (with/without viewdirs)
- Add test for RaySampler (stratified and hierarchical)
- Add test for VolumeRenderer
- Add test for cumprod_exclusive utility
- Add integration test for full pipeline
- Add parameter counting tests"

# 17. Documentation
git add README.md
git commit -m "docs: add comprehensive README

- Add project overview and architecture
- Document installation steps
- Add usage examples for training and rendering
- Document customization options
- Add output file descriptions
- Include performance notes
- Add references to original paper"

# 18. Quick reference
git add QUICK_REFERENCE.md
git commit -m "docs: add quick reference guide

- Add file structure overview
- Document all classes and their configs
- Add common workflow examples
- Include configuration presets
- Add command-line quick reference
- Document troubleshooting tips
- Include key equations"

# 19. Implementation summary
git add IMPLEMENTATION_SUMMARY.md
git commit -m "docs: add implementation summary

- Document complete feature list
- Explain design principles
- Add usage examples
- Document file organization
- List advantages of the design
- Add getting started guide
- Include implementation notes"

# 20. Final polish
git add .
git commit -m "chore: final project polish

- Make scripts executable
- Verify all imports
- Check type hints consistency
- Ensure docstring completeness
- Validate file organization"

# Tag the release
git tag -a v1.0.0 -m "Release version 1.0.0

Complete object-oriented NeRF implementation with:
- Clean separation of concerns
- Dataclass-based configuration system
- Comprehensive documentation
- Unit tests
- Training and rendering interfaces
- Example usage scripts"
```

## Commit Message Convention

This project follows the [Conventional Commits](https://www.conventionalcommits.org/) specification:

**Format**: `<type>: <description>`

**Types used**:
- `feat`: New features
- `docs`: Documentation changes
- `test`: Adding or updating tests
- `chore`: Maintenance tasks

**Principles**:
1. **Logical ordering**: Build from foundation (configs) to higher-level (interfaces)
2. **Single responsibility**: Each commit does one thing
3. **Descriptive messages**: Body explains what and why, not just what
4. **Incremental**: Each commit leaves project in working state
5. **Atomic**: Related changes grouped together

## Alternative Branching Strategy

For collaborative development, you might use feature branches:

```bash
# Feature branch workflow
git checkout -b feat/configuration-system
# ... work on configs ...
git commit -m "feat: add configuration dataclass system"
git checkout main
git merge feat/configuration-system

git checkout -b feat/camera-module
# ... work on camera ...
git commit -m "feat: implement Camera class for ray generation"
git checkout main
git merge feat/camera-module

# Continue for each major component...
```

## Semantic Versioning

After initial release, follow semantic versioning for updates:

```bash
# v1.0.1 - Bug fixes
git commit -m "fix: correct ray direction normalization in Camera.get_rays()"
git tag -a v1.0.1 -m "Bug fix release"

# v1.1.0 - New features (backwards compatible)
git commit -m "feat: add support for custom camera intrinsics"
git tag -a v1.1.0 -m "Feature release: custom camera intrinsics"

# v2.0.0 - Breaking changes
git commit -m "feat!: redesign config system for better extensibility

BREAKING CHANGE: ModelConfig constructor signature changed"
git tag -a v2.0.0 -m "Major release: config system redesign"
```