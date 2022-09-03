#!/usr/bin/env python3
"""
Test script to verify NeRF implementation.
"""
import torch
import numpy as np
from modules import (
    CameraConfig,
    Camera,
    EncoderConfig,
    PositionalEncoder,
    ModelConfig,
    NeRF,
    SamplingConfig,
    HierarchicalSamplingConfig,
    RaySampler,
    RenderConfig,
    VolumeRenderer,
)


def test_camera():
    """Test camera ray generation."""
    print("Testing Camera...")

    device = torch.device("cpu")
    config = CameraConfig(height=100, width=100, focal_length=138.88, near=2.0, far=6.0)
    camera = Camera(config, device)

    # Create test pose
    pose = torch.eye(4)
    pose[:3, -1] = torch.tensor([0.0, 0.0, -4.0])

    # Generate rays
    rays_o, rays_d = camera.get_rays(pose)

    assert rays_o.shape == (100, 100, 3), f"Expected (100, 100, 3), got {rays_o.shape}"
    assert rays_d.shape == (100, 100, 3), f"Expected (100, 100, 3), got {rays_d.shape}"

    # Check ray origins are at camera position
    assert torch.allclose(rays_o[0, 0], pose[:3, -1]), "Ray origin mismatch"

    print("  ✓ Camera test passed")


def test_encoder():
    """Test positional encoder."""
    print("Testing PositionalEncoder...")

    config = EncoderConfig(d_input=3, n_freqs=10, log_space=True)
    encoder = PositionalEncoder(config)

    # Test input
    x = torch.randn(100, 3)
    encoded = encoder(x)

    expected_dim = 3 * (1 + 2 * 10)  # 3 * 21 = 63
    assert encoded.shape == (
        100,
        expected_dim,
    ), f"Expected (100, {expected_dim}), got {encoded.shape}"

    # Check output dimension matches config
    assert encoder.d_output == expected_dim, f"Output dimension mismatch"

    print("  ✓ PositionalEncoder test passed")


def test_model():
    """Test NeRF model."""
    print("Testing NeRF Model...")

    # Test without view directions
    config_no_viewdirs = ModelConfig(
        d_input=63, n_layers=2, d_filter=128, skip=[], d_viewdirs=None
    )
    model_no_viewdirs = NeRF(config_no_viewdirs)

    x = torch.randn(100, 63)
    output = model_no_viewdirs(x)

    assert output.shape == (100, 4), f"Expected (100, 4), got {output.shape}"
    print("  ✓ Model without viewdirs test passed")

    # Test with view directions
    config_with_viewdirs = ModelConfig(
        d_input=63, n_layers=2, d_filter=128, skip=[], d_viewdirs=27
    )
    model_with_viewdirs = NeRF(config_with_viewdirs)

    viewdirs = torch.randn(100, 27)
    output = model_with_viewdirs(x, viewdirs=viewdirs)

    assert output.shape == (100, 4), f"Expected (100, 4), got {output.shape}"
    print("  ✓ Model with viewdirs test passed")


def test_sampler():
    """Test ray sampler."""
    print("Testing RaySampler...")

    device = torch.device("cpu")
    stratified_config = SamplingConfig(n_samples=64, perturb=True, inverse_depth=False)
    hierarchical_config = HierarchicalSamplingConfig(
        n_samples_hierarchical=64, perturb=False
    )

    sampler = RaySampler(stratified_config, hierarchical_config, device)

    # Test stratified sampling
    rays_o = torch.randn(100, 3)
    rays_d = torch.randn(100, 3)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)

    pts, z_vals = sampler.sample_stratified(rays_o, rays_d, near=2.0, far=6.0)

    assert pts.shape == (100, 64, 3), f"Expected (100, 64, 3), got {pts.shape}"
    assert z_vals.shape == (100, 64), f"Expected (100, 64), got {z_vals.shape}"

    # Check depth values are in valid range
    assert torch.all(z_vals >= 2.0) and torch.all(
        z_vals <= 6.0
    ), "Depth values out of range"

    print("  ✓ Stratified sampling test passed")

    # Test hierarchical sampling
    weights = torch.rand(100, 64)
    weights = weights / weights.sum(dim=-1, keepdim=True)

    pts_h, z_vals_combined, z_samples = sampler.sample_hierarchical(
        rays_o, rays_d, z_vals, weights
    )

    assert pts_h.shape == (100, 128, 3), f"Expected (100, 128, 3), got {pts_h.shape}"
    assert z_vals_combined.shape == (
        100,
        128,
    ), f"Expected (100, 128), got {z_vals_combined.shape}"

    print("  ✓ Hierarchical sampling test passed")


def test_volume_renderer():
    """Test volume renderer."""
    print("Testing VolumeRenderer...")

    device = torch.device("cpu")
    config = RenderConfig(raw_noise_std=0.0, white_bkgd=False)
    renderer = VolumeRenderer(config, device)

    # Test rendering
    n_rays = 100
    n_samples = 64

    raw = torch.randn(n_rays, n_samples, 4)
    z_vals = torch.linspace(2.0, 6.0, n_samples).unsqueeze(0).expand(n_rays, -1)
    rays_d = torch.randn(n_rays, 3)
    rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)

    rgb_map, depth_map, acc_map, weights = renderer.raw2outputs(raw, z_vals, rays_d)

    assert rgb_map.shape == (n_rays, 3), f"Expected ({n_rays}, 3), got {rgb_map.shape}"
    assert depth_map.shape == (n_rays,), f"Expected ({n_rays},), got {depth_map.shape}"
    assert acc_map.shape == (n_rays,), f"Expected ({n_rays},), got {acc_map.shape}"
    assert weights.shape == (
        n_rays,
        n_samples,
    ), f"Expected ({n_rays}, {n_samples}), got {weights.shape}"

    # Check RGB values are in valid range
    assert torch.all(rgb_map >= 0) and torch.all(
        rgb_map <= 1
    ), "RGB values out of range"

    # Check weights sum to approximately 1
    weight_sums = weights.sum(dim=-1)
    assert torch.allclose(weight_sums, acc_map, atol=1e-5), "Weight sum mismatch"

    print("  ✓ VolumeRenderer test passed")


def test_cumprod_exclusive():
    """Test cumulative product function."""
    print("Testing cumprod_exclusive...")

    device = torch.device("cpu")
    config = RenderConfig(raw_noise_std=0.0, white_bkgd=False)
    renderer = VolumeRenderer(config, device)

    # Test case
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    result = renderer.cumprod_exclusive(x)
    expected = torch.tensor([1.0, 1.0, 2.0, 6.0])

    assert torch.allclose(result, expected), f"Expected {expected}, got {result}"

    print("  ✓ cumprod_exclusive test passed")


def test_model_parameters():
    """Test model parameter counts."""
    print("Testing Model Parameters...")

    configs = [
        (
            "Small",
            ModelConfig(d_input=63, n_layers=2, d_filter=64, skip=[], d_viewdirs=None),
        ),
        (
            "Medium",
            ModelConfig(d_input=63, n_layers=2, d_filter=128, skip=[], d_viewdirs=27),
        ),
        (
            "Large",
            ModelConfig(d_input=63, n_layers=8, d_filter=256, skip=(4,), d_viewdirs=27),
        ),
    ]

    for name, config in configs:
        model = NeRF(config)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {name} model: {n_params:,} parameters")

    print("  ✓ Parameter counting test passed")


def test_integration():
    """Test full integration of components."""
    print("Testing Integration...")

    device = torch.device("cpu")

    # Setup components
    camera_config = CameraConfig(height=50, width=50, focal_length=138.88)
    camera = Camera(camera_config, device)

    encoder_config = EncoderConfig(d_input=3, n_freqs=4, log_space=True)
    encoder = PositionalEncoder(encoder_config)

    model_config = ModelConfig(
        d_input=encoder.d_output, n_layers=2, d_filter=64, skip=[], d_viewdirs=None
    )
    model = NeRF(model_config)

    sampling_config = SamplingConfig(n_samples=32, perturb=False)
    sampler = RaySampler(sampling_config, None, device)

    render_config = RenderConfig()
    renderer = VolumeRenderer(render_config, device)

    # Create pose and get rays
    pose = torch.eye(4)
    pose[:3, -1] = torch.tensor([0.0, 0.0, -4.0])

    rays_o, rays_d = camera.get_rays(pose)
    rays_o = rays_o.reshape(-1, 3)[:100]  # Take first 100 rays
    rays_d = rays_d.reshape(-1, 3)[:100]

    # Sample points
    pts, z_vals = sampler.sample_stratified(rays_o, rays_d, 2.0, 6.0)

    # Encode and run model
    pts_flat = pts.reshape(-1, 3)
    encoded = encoder(pts_flat)

    with torch.no_grad():
        raw = model(encoded)

    raw = raw.reshape(list(pts.shape[:2]) + [4])

    # Render
    rgb_map, depth_map, acc_map, weights = renderer.raw2outputs(raw, z_vals, rays_d)

    assert rgb_map.shape == (100, 3), "Integration test failed: RGB shape mismatch"
    assert not torch.isnan(rgb_map).any(), "Integration test failed: NaN in output"

    print("  ✓ Integration test passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running NeRF Implementation Tests")
    print("=" * 60)
    print()

    tests = [
        test_camera,
        test_encoder,
        test_model,
        test_sampler,
        test_volume_renderer,
        test_cumprod_exclusive,
        test_model_parameters,
        test_integration,
    ]

    failed = []
    for test in tests:
        try:
            test()
        except Exception as e:
            print(f"  ✗ {test.__name__} failed: {e}")
            failed.append(test.__name__)

    print()
    print("=" * 60)
    if not failed:
        print("All tests passed! ✓")
    else:
        print(f"{len(failed)} test(s) failed:")
        for name in failed:
            print(f"  - {name}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
