# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

- Inpainting from the image editor repainted the whole image instead of only the painted area: the browser exports the mask as an opaque RGBA PNG, and its alpha channel was read as "repaint everything".

## [0.1.0] - 2026-12-19

### Added

- First public release.
- Demo video, screenshots and example prompts in the README.

### Requirements

- Python 3.12 or newer (3.15 recommended), Node.js 24 or newer (26 recommended).
- PyTorch 2.16 with CUDA 13.2 (`cu132`) for GTX 16xx / RTX 20xx and newer with driver 580+; PyTorch 2.14 with CUDA 12.6 (`cu126`) for GTX 10xx cards and older drivers. The installers pick the right build.
- Works around `torch.jit.script` being removed in PyTorch 2.16, which the CodeFormer architecture in spandrel_extra_arches still uses.

[Unreleased]: https://github.com/asimonchyk/monch-ai-image-studio/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/asimonchyk/monch-ai-image-studio/releases/tag/v0.1.0
