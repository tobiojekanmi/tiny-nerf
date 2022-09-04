# **NeRF Implementation for Lego Dataset**

This is a minimal implementation of Neural Radiance Fields (NeRF) for the Lego dataset.

## **Project Structure**

```
nerf_implementation/
├── modules/                    # Core implementation modules
│   ├── __init__.py            # Package initialization
│   ├── config.py              # Configuration dataclasses
│   ├── camera.py              # Camera class for ray generation
│   ├── encoder.py             # Positional encoder
│   ├── model.py               # NeRF model architecture
│   ├── sampling.py            # Stratified and hierarchical sampling
│   ├── rendering.py           # Volume rendering
│   ├── dataset.py             # Lego dataset loader
│   ├── trainer.py             # Training orchestration
│   └── utils.py               # Utility functions
├── tests.py                   # Tests for modules
├── train.py                   # Training interface script
└── render.py                  # Rendering interface script
```

## **Installation**

```bash
# Required packages
pip install -r requiremnts.txt
```


## **Experiment Results**

<div style="display: flex; flex-wrap: wrap; justify-content: space-around;">
  <div style="flex: 1; padding: 10px;">
    <img src="assets/10.png" alt="Rendered vs Baseline Image" style="width:95%; height:auto;" />
  </div>
</div>


## **Usage**

### **Training**

```bash
# Basic training with default parameters
python train.py --data_path tiny_nerf_data.npz --output_dir ./outputs

# Download data and train
python train.py --download --n_iters 10000

# Train with custom settings
python train.py \
    --data_path tiny_nerf_data.npz \
    --output_dir ./my_outputs \
    --n_iters 15000 \
    --n_training 100 \
    --device cuda
```

**Training Options:**
- `--data_path`: Path to dataset file (default: `tiny_nerf_data.npz`)
- `--output_dir`: Directory for outputs (default: `./outputs`)
- `--n_training`: Number of training images (default: 100)
- `--testimg_idx`: Test image index (default: 101)
- `--n_iters`: Training iterations (default: 10000)
- `--n_restarts`: Restart attempts if training stalls (default: 10)
- `--device`: Device to use (default: auto-detect)
- `--download`: Download dataset if not present

### **Rendering**

```bash
# Render a view using trained models
python render.py \
    --model_path ./outputs \
    --data_path tiny_nerf_data.npz \
    --output_path ./rendered_view.png

# Render with comparison to target
python render.py \
    --model_path ./outputs \
    --compare_target \
    --output_path ./comparison.png
```

**Rendering Options:**
- `--model_path`: Directory with trained models (default: `./outputs`)
- `--data_path`: Path to dataset (default: `tiny_nerf_data.npz`)
- `--output_path`: Output image path (default: `./rendered_view.png`)
- `--pose_idx`: Pose index to render (default: 101)
- `--device`: Device to use (default: auto-detect)
- `--chunksize`: Processing chunk size (default: 16384)
- `--compare_target`: Show comparison with target image

## **Customization**

### **Modifying Training Parameters**

You can customize training by modifying the configuration in `train.py`:

```python
# Example: Change model architecture
coarse_model_config = ModelConfig(
    d_input=63,
    n_layers=4,      # More layers
    d_filter=256,    # Larger model
    skip=[2],        # Skip connections
    d_viewdirs=27
)

# Example: Adjust sampling
sampling_config = SamplingConfig(
    n_samples=128,   # More samples per ray
    perturb=True,
    inverse_depth=False
)
```

### **Using the Modules Directly**

You can also use the modules directly in your own scripts:

```python
import torch
from modules import (
    NeRFConfig, CameraConfig, EncoderConfig,
    LegoDataset, NeRFTrainer
)

# Load data
dataset = LegoDataset('tiny_nerf_data.npz', device='cuda')

# Create configuration
config = NeRFConfig(
    camera=CameraConfig(
        height=dataset.height,
        width=dataset.width,
        focal_length=dataset.focal.item()
    ),
    encoder=EncoderConfig(n_freqs=10),
    # ... other configs
)

# Train
trainer = NeRFTrainer(config, dataset, torch.device('cuda'))
success, train_psnrs, val_psnrs = trainer.train()
```

## **Output Files**

After training, the following files are saved in the output directory:

- `nerf_coarse.pt`: Coarse NeRF model weights
- `nerf_fine.pt`: Fine NeRF model weights
- `training_history.pt`: Training and validation PSNR history


## **Performance Notes**

- Training on CPU: ~4-5 hours for 10,000 iterations
- Training on GPU: ~30-45 minutes for 10,000 iterations
- Memory usage: ~2-4GB GPU memory with default settings
- Recommended: Use GPU with at least 4GB memory

## **References**

- Original NeRF paper: [Mildenhall et al., "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis"](https://www.matthewtancik.com/nerf)
- Dataset source: [Tiny NeRF Data](http://cseweb.ucsd.edu/~viscomp/projects/LF/papers/ECCV20/nerf/)

## **License**

This implementation is for educational purposes. Please refer to the original NeRF paper for research use.
