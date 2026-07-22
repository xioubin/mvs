# Optical-Flow Camera Motion Estimation

An exploratory OpenCV script that estimates dominant motion direction and a coarse camera-motion category from video using dense optical flow.

> [!IMPORTANT]
> Despite the repository name `mvs`, the checked-in code does not implement multi-view stereo. It contains a single optical-flow video analysis script.
>
> The source includes a comment stating that the origin of part of the optical-flow trajectory code is no longer known. Until provenance is established, do not present the entire implementation as original work or assume it can be redistributed under an open-source license.

## Overview

The script processes a local video and:

- computes Farnebäck dense optical flow between grayscale frames
- samples the flow field on a regular grid
- converts sampled vectors into angles and translation magnitudes
- estimates a dominant direction from the angle distribution
- clusters translation magnitudes with K-Means
- assigns a heuristic `Panning` or `Trucking` label
- draws sampled trajectories and motion text
- writes an annotated MP4 video

## Pipeline

```mermaid
flowchart LR
    A["Input video"] --> B["Read adjacent frames"]
    B --> C["Convert to grayscale"]
    C --> D["Farnebäck optical flow"]
    D --> E["Sample vector grid"]
    E --> F["Angles and magnitudes"]
    F --> G["Mode / average statistics"]
    F --> H["K-Means on magnitudes"]
    G --> I["Direction label"]
    H --> J["Panning / trucking heuristic"]
    I --> K["Annotated output video"]
    J --> K
```

## Repository structure

```text
.
├── opticalflow.py    # Complete video-processing script
├── requirements.txt  # Pinned Python environment
└── .gitignore        # Local videos, outputs, caches, and environments
```

No sample video, expected output, benchmark, test, or calibration data is included.

## Requirements

The committed environment includes:

- OpenCV
- NumPy
- SciPy
- scikit-learn
- Matplotlib and its dependencies

Install all pinned versions from `requirements.txt`.

A system codec capable of writing MP4 with the `mp4v` four-character code is also required by the current implementation.

## Installation

Clone the repository and create an isolated environment:

```bash
git clone https://github.com/xioubin/mvs.git
cd mvs

python -m venv .venv
```

Activate the environment:

```bash
# Linux or macOS
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Input configuration

The script currently defines the input directory and filename directly in `opticalflow.py`:

```python
dir_path = "data"
filename = "419977240_6628933110545141_3090486628007442017_n.mp4"
```

Before running it, replace `filename` with your own local video:

```text
data/
└── input.mp4
```

Then update the source:

```python
dir_path = "data"
filename = "input.mp4"
```

Local data is excluded by `.gitignore`.

## Usage

Run:

```bash
python opticalflow.py
```

The output filename is derived from the input:

```text
motion_<input-name>.mp4
```

For `input.mp4`, the expected output path is:

```text
motion_input.mp4
```

The script does not currently expose command-line arguments or print a final summary.

## Method details

### Dense optical flow

The script calls `cv.calcOpticalFlowFarneback` with fixed parameters and samples the resulting field every eight pixels by default.

Each sampled vector is converted into:

- an angle in degrees
- a Euclidean translation magnitude
- a line segment used for visualization

### Direction heuristic

The modal flow angle is mapped to:

| Angle range | Label |
| --- | --- |
| `[-135°, -45°)` | Upward |
| `[-45°, 45°)` | Left |
| `[135°, 180°]` or `[-180°, -135°)` | Right |
| Remaining range | Downward |

These labels follow the current coordinate/sign convention and have not been validated against labelled video.

### Motion-type heuristic

After removing zero magnitudes and trimming both tails, translation values are divided into three K-Means clusters. The ratio between the smallest and largest cluster centres is used as a heuristic:

- ratio above `0.6`: `Panning`
- otherwise: `Trucking`

This is an exploratory rule, not a generally valid geometric camera-motion estimator.

## Current limitations

- The input path is hard-coded.
- The output codec, sampling step, thresholds, K-Means settings, and labels are fixed in source code.
- Input-open and video-writer initialization are not validated.
- The script samples flow only when an internal counter reaches three, while updating the previous frame on every iteration.
- Annotated frames are converted to BGR only on sampled iterations; other frames remain grayscale even though the writer is initialized for color output.
- `estimate_motion` returns a different number of values when fewer than three inliers are available, while the caller always expects five.
- Empty or all-zero flow arrays can make mode and average calculations invalid.
- Cluster-centre ratio calculation does not guard against division by zero.
- SciPy `mode` return-shape behavior can vary across versions and should be normalized explicitly.
- Direction labels depend on image coordinates and may appear counterintuitive.
- The `Panning` versus `Trucking` threshold is not supported by a documented dataset or citation.
- The capture object is not explicitly released.
- No structured per-frame results are exported.
- There are no tests, sample fixtures, quality metrics, or reproducible expected outputs.
- Some imports and local variables are unused.
- The source/provenance of part of the flow-line implementation is unknown.

## Responsible attribution

Before publishing this as a portfolio project:

1. identify the original source of any copied or adapted functions
2. preserve the original copyright and license notices
3. describe personal modifications separately from upstream code
4. obtain permission where the original license is absent or incompatible
5. avoid claiming the complete algorithm as original work

If provenance cannot be established, consider keeping the repository private or replacing the uncertain portions with a clean, independently written implementation based on cited OpenCV documentation and published methods.

## Suggested next steps

1. Refactor processing into reusable functions and add a `main()` guard.
2. Add command-line arguments for input, output, step, thresholds, and codec.
3. Validate capture/writer initialization and always release both resources.
4. Normalize output frames to one channel format.
5. Fix low-inlier, empty-flow, mode-shape, and zero-division paths.
6. Export per-frame direction, magnitude, ratio, and confidence as CSV or JSON.
7. Replace heuristic labels with a documented model grounded in camera geometry.
8. Add synthetic translation, rotation, zoom, and static-scene fixtures.
9. Establish provenance and add the correct repository-level license.

## License

No repository-level license is present, and the provenance of part of the implementation is explicitly unknown. The code should not be assumed to be open source or freely redistributable until those questions are resolved.
