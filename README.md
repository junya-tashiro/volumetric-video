# Volumetric Video Processing

A Python implementation of volumetric video reconstruction from multi-view camera arrays, combining voxel carving and multi-view color voting to generate time-varying 3D point clouds.

## Overview

This project reconstructs dynamic 3D scenes from synchronized multi-camera video footage. It processes each video frame through a two-phase pipeline:

1. **Voxel Carving**: Reconstructs 3D geometry using visual hull carving from binary masks
2. **Color Voting**: Assigns accurate RGB colors to reconstructed voxels using weighted multi-view fusion

The output is a sequence of colored point clouds (PLY format) that can be rendered from arbitrary viewpoints.

## Features

- **Multi-camera synchronization**: Process synchronized footage from 8+ camera angles
- **Accurate 3D reconstruction**: Voxel carving with configurable resolution
- **Robust color estimation**: Weighted color voting with view-dependent confidence
- **Flexible rendering**: Generate videos from any virtual camera position
- **Blender integration**: Dataset generation pipeline using Blender
- **Comprehensive debugging**: Validation tools for each processing stage

## Requirements

- Python 3.8+
- Blender 3.0+ (for dataset generation)

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd 2_volumetric_video

# Install dependencies
pip install -r requirements.txt
```

**Dependencies:**
- `numpy>=1.24.0` - Numerical computing
- `opencv-python>=4.8.0` - Image processing and camera models
- `open3d>=0.17.0` - 3D visualization and point cloud handling
- `pillow>=10.0.0` - Image I/O operations
- `tqdm>=4.66.0` - Progress bars
- `scipy>=1.11.0` - Scientific computing

## Quick Start

### 1. Generate Dataset with Blender

Create your scene in Blender, then export multi-view data:

```bash
blender your_scene.blend --python blender_dataset.py
```

This generates in the `data/` directory:
- `cam_00/` through `cam_07/`: RGB images and binary masks for each camera
- `camera_params.json`: Intrinsic and extrinsic camera parameters
- `scene_bbox.json`: 3D bounding box for the reconstruction volume

### 2. Run 3D Reconstruction Pipeline

Process all frames to generate point clouds:

```bash
# Basic execution (sequential processing)
python main.py

# ⚡ Recommended: Parallel processing (6-7x faster)
python main.py --parallel

# 🚀 GPU acceleration (10-50x faster, requires PyTorch)
pip install torch
python main.py --gpu

# 🔥 Maximum speed: GPU + Parallel (40-100x faster)
python main.py --gpu --parallel
```

**Advanced Options:**
- `--parallel`: Enable multiprocessing (6-7x speedup)
- `--num-workers N`: Set number of parallel workers
- `--gpu`: Enable GPU acceleration (10-50x speedup)
- `--gpu-device DEVICE`: Specify device (cuda/mps/cpu)
- `--incremental`: Use temporal coherence (2-4x speedup)
- `--resolution N`: Voxel resolution (default: 256)
- `--no-hierarchical`: Disable octree optimization
- `--save-images`: Save rendered images

**See [OPTIMIZATION.md](OPTIMIZATION.md) for detailed performance guide.**

**Output:** `output/frame_0000.ply`, `output/frame_0001.ply`, ...

Each PLY file contains:
- 3D point coordinates (reconstructed via voxel carving)
- RGB colors (estimated via multi-view color voting)

### 3. Render Video from Virtual Camera

Generate a video from an arbitrary viewpoint:

```bash
python render_video.py \
  --input-dir output \
  --output-video volumetric_video.mp4 \
  --fps 30 \
  --camera-pos 3.0 3.0 3.0 \
  --look-at 0.0 0.0 1.0
```

**Available Options:**
- `--input-dir`: Directory containing PLY files
- `--output-video`: Output video filename
- `--fps`: Video frame rate (default: 30)
- `--camera-pos`: Virtual camera position (x y z)
- `--look-at`: Point to look at (x y z)
- `--up`: Camera up vector (x y z, default: 0 0 1)

**Example Camera Positions:**

```bash
# View from the left
python render_video.py --camera-pos -5.0 0.0 2.0 --look-at 0.0 0.0 1.0

# Bird's eye view
python render_video.py --camera-pos 0.0 0.0 5.0 --look-at 0.0 0.0 0.0

# Diagonal view
python render_video.py --camera-pos 3.0 3.0 3.0 --look-at 0.0 0.0 1.0
```

## Project Structure

```
2_volumetric_video/
├── specification/          # Technical documentation
│   ├── overall.md           # System architecture
│   ├── blender_export.md    # Blender dataset format
│   ├── camera_model.md      # Camera calibration specs
│   ├── voxel_carving.md     # Voxel carving algorithm
│   ├── color_voting.md      # Color voting method
│   └── rendering_open3d.md  # Rendering pipeline
├── src/                    # Core implementation
│   ├── camera_model.py      # Camera projection and transformations
│   ├── voxel_carving.py     # Visual hull reconstruction
│   ├── color_voting.py      # Multi-view color fusion
│   ├── rendering.py         # Point cloud rendering
│   ├── pipeline.py          # End-to-end processing
│   └── utils.py             # Helper functions
├── debug/                  # Debugging and validation tools
│   ├── debug_camera.py      # Camera parameter validation
│   ├── debug_camera_scene.py # Coordinate system verification
│   ├── debug_color_voting.py # Color voting visualization
│   ├── debug_coord_system.py # Coordinate transform tests
│   ├── debug_masks.py       # Mask quality checks
│   ├── debug_multi_cam.py   # Multi-camera calibration
│   ├── debug_ply.py         # Point cloud inspection
│   ├── debug_transform.py   # Transform matrix validation
│   ├── debug_voxel_projection.py # Voxel projection tests
│   └── verify_spec.py       # Specification compliance
├── data/                   # Input data (Blender output)
│   ├── camera_params.json   # Camera calibration
│   ├── scene_bbox.json      # Scene bounds
│   ├── cam_00/ ... cam_07/  # Per-camera images and masks
│   └── plane_only/          # Background reference images
├── output/                 # Generated PLY files
├── main.py                 # Main processing pipeline
├── test_frame.py           # Single-frame test
├── render_video.py         # Video rendering script
├── blender_dataset.py      # Blender data exporter
├── create_mask.py          # Mask generation utilities
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

## Algorithm Overview

### Voxel Carving

The voxel carving algorithm reconstructs 3D geometry using the visual hull approach:

1. **Voxel Grid Initialization**: Discretize the scene bounding box into a regular 3D grid
2. **Binary Mask Projection**: Project each voxel center to all camera views
3. **Occupancy Test**: Keep voxels visible in foreground masks from all cameras
4. **Point Cloud Export**: Convert occupied voxels to 3D points

### Multi-view Color Voting

Color estimation uses confidence-weighted voting from multiple views:

1. **Visibility Check**: Determine which cameras observe each voxel
2. **Weight Calculation**: Compute per-camera weights based on:
   - Viewing angle (prefer frontal views)
   - Distance to camera (prefer closer cameras)
   - Mask confidence (prefer high-contrast boundaries)
3. **Color Fusion**: Weighted average of RGB values from all visible cameras

## Testing and Debugging

### Single Frame Test

Test the pipeline on a single frame:

```bash
python test_frame.py
```

### Debug Scripts

Validate specific components:

```bash
# Verify color voting accuracy
python debug/debug_color_voting.py

# Check camera-scene coordinate system
python debug/debug_camera_scene.py

# Validate coordinate transformations
python debug/debug_coord_system.py

# Inspect voxel projection
python debug/debug_voxel_projection.py

# List all debug scripts
ls debug/
```

## Troubleshooting

### No PLY files generated

1. Verify `data/` directory exists and contains camera data
2. Check `camera_params.json` and `scene_bbox.json` are valid JSON
3. Run `python test_frame.py` to test single-frame processing
4. Check terminal output for error messages

### Incorrect colors in output

- Run `python debug/debug_color_voting.py` to visualize color voting
- Verify mask quality using `python debug/debug_masks.py`
- Check camera synchronization across all views

### Camera parameters not working

- Validate camera matrices with `python debug/debug_camera_scene.py`
- Verify coordinate system conventions (right-handed, Z-up)
- Check Blender export matches expected format in `specification/blender_export.md`

### Memory issues with large datasets

- Reduce voxel resolution in configuration
- Process frames in batches
- Use lower resolution input images

## Configuration

Key parameters can be adjusted in the source code:

- **Voxel resolution**: `src/voxel_carving.py` - Grid subdivision level
- **Color voting weights**: `src/color_voting.py` - View angle and distance thresholds
- **Scene bounds**: `data/scene_bbox.json` - Reconstruction volume
- **Camera parameters**: `data/camera_params.json` - Calibration data

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## License

[Specify your license here]

## Citation

If you use this code in your research, please cite:

```
[Add citation information]
```

## Acknowledgments

This implementation is based on classical computer vision techniques:
- Voxel carving / Visual hull reconstruction
- Multi-view stereo principles
- Weighted color fusion methods

## Contact

[Add contact information or links]
