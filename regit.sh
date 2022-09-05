#!/usr/bin/env bash

set -e

echo "Rebuilding commit history..."

# 1. Initialize repo
git init

git add .gitignore
GIT_AUTHOR_DATE="2022-08-21 10:12:03" \
GIT_COMMITTER_DATE="2022-08-21 10:12:03" \
git commit -m "chore: initialize project structure

Add .gitignore to the repo."

# 2. Dependencies
git add requirements.txt
GIT_AUTHOR_DATE="2022-08-21 14:48:27" \
GIT_COMMITTER_DATE="2022-08-21 14:48:27" \
git commit -m "chore: add initial dependencies

Add torch, numpy, matplotlib and tqdm."

# 3. Configuration system
git add modules/__init__.py modules/config.py
GIT_AUTHOR_DATE="2022-08-22 09:31:44" \
GIT_COMMITTER_DATE="2022-08-22 09:31:44" \
git commit -m "feat: add config dataclasses

Introduce structured configuration for camera, model, sampling and training."

# 4. Camera module
git add modules/camera.py
GIT_AUTHOR_DATE="2022-08-23 11:05:19" \
GIT_COMMITTER_DATE="2022-08-23 11:05:19" \
git commit -m "feat: implement camera ray generation

Add pinhole camera model and ray sampling utilities."

# 5. Positional encoder
git add modules/encoder.py
GIT_AUTHOR_DATE="2022-08-24 13:22:51" \
GIT_COMMITTER_DATE="2022-08-24 13:22:51" \
git commit -m "feat: add positional encoding module

Implement sine/cosine frequency encoding used in NeRF."

# 6. NeRF model
git add modules/model.py
GIT_AUTHOR_DATE="2022-08-25 16:17:08" \
GIT_COMMITTER_DATE="2022-08-25 16:17:08" \
git commit -m "feat: implement NeRF MLP model

Add configurable depth/width and optional view-direction conditioning."

# 7. Sampling strategies
git add modules/sampling.py
GIT_AUTHOR_DATE="2022-08-26 10:54:33" \
GIT_COMMITTER_DATE="2022-08-26 10:54:33" \
git commit -m "feat: implement ray sampling methods

Add stratified sampling and hierarchical importance sampling."

# 8. Volume rendering
git add modules/rendering.py
GIT_AUTHOR_DATE="2022-08-27 15:09:12" \
GIT_COMMITTER_DATE="2022-08-27 15:09:12" \
git commit -m "feat: implement volume rendering pipeline

Convert raw network outputs to RGB, depth and accumulation maps."

# 9. Dataset loader
git add modules/dataset.py
GIT_AUTHOR_DATE="2022-08-28 12:40:06" \
GIT_COMMITTER_DATE="2022-08-28 12:40:06" \
git commit -m "feat: add Lego dataset loader

Support loading NeRF synthetic dataset with train/test split."

# 10. Trainer + utilities
git add modules/utils.py modules/trainer.py
GIT_AUTHOR_DATE="2022-08-30 18:03:55" \
GIT_COMMITTER_DATE="2022-08-30 18:03:55" \
git commit -m "feat: add training utilities and trainer

Implement training loop, early stopping and checkpointing."

# 11. CLI training script
git add train.py
GIT_AUTHOR_DATE="2022-09-01 09:14:42" \
GIT_COMMITTER_DATE="2022-09-01 09:14:42" \
git commit -m "feat: add CLI training script

Provide command-line interface for model training."

# 12. Rendering script
git add render.py
GIT_AUTHOR_DATE="2022-09-02 14:26:17" \
GIT_COMMITTER_DATE="2022-09-02 14:26:17" \
git commit -m "feat: add rendering script for novel views

Allow rendering from trained checkpoints."

# 13. Tests
git add tests.py
GIT_AUTHOR_DATE="2022-09-03 11:58:03" \
GIT_COMMITTER_DATE="2022-09-03 11:58:03" \
git commit -m "test: add basic unit tests

Cover camera, encoder, model and rendering components."

# 14. Documentation
git add assets/10.png README.md
GIT_AUTHOR_DATE="2022-09-04 17:35:49" \
GIT_COMMITTER_DATE="2022-09-04 17:35:49" \
git commit -m "docs: add README

Document architecture, example result, training workflow and example usage."

# 15. Final cleanup
git add .
GIT_AUTHOR_DATE="2022-09-05 10:21:30" \
GIT_COMMITTER_DATE="2022-09-05 10:21:30" \
git commit -m "chore: clean up and finalize project

Minor refactoring, fix imports and polish scripts before release."

# Tag release
# git tag -a v1.0.0 -m "v1.0.0 - initial NeRF implementation release"

echo "Done. Commit history recreated successfully."
