# TRELLIS.3

TRELLIS.3 is a 3D shape generation project supporting text, single-image,
multi-view, and combined text-and-image inputs.

This release does not include model weights.

## Installation

Use Linux, Python 3.12, a BF16-capable NVIDIA GPU and a CUDA toolkit matching
your CUDA build of PyTorch. Install Mesa EGL for CPU rendering and a C++
compiler for the bundled CuMesh extension. For example, on Ubuntu:

```bash
cd TRELLIS.3
sudo apt-get install build-essential libegl-mesa0 libgl1-mesa-dri
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
# Install the appropriate CUDA builds of torch and torchvision first.
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation ./extensions/CuMesh
```

## Weights

This release does not include model weights.
Qwen3-VL, DINOv3 and RMBG-2.0 are separate
dependencies and are downloaded on first use unless provided locally. Request
access to DINOv3 and RMBG-2.0, then run `hf auth login` in the
same environment. The Bria open weights are for non-commercial use under
their license. The models run locally; no image API is used.

- https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct
- https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
- https://huggingface.co/briaai/RMBG-2.0

For offline matting, set `RMBG_MODEL_PATH` to a trusted local RMBG-2.0
snapshot containing the weights, configuration and model Python files.

## Run

```bash
python app.py
```

Open http://127.0.0.1:7860. Drop up to 16 images of the same object into the
prompt box, enter optional text, and click **Generate**. For text alone, just
type a prompt. The default resolution is 1024. **Advanced** exposes the seed,
steps per stage, CFG and internal guidance strengths and time intervals,
CFG rescale and timestep shift. Each request writes `mesh.ply`, MP4s, stills,
and `sample_metadata.json` under `outputs/<request-id>/`.

## Python

```python
from trellis3.pipelines import Trellis3ShapeToolkit

pipeline = Trellis3ShapeToolkit.from_checkpoint("./checkpoints/shape", device="cuda:0")
result = pipeline.generate(
    ["front.png", "side.jpg"], prompt="a ceramic teapot",
    resolution=1024, seed=42, output_dir="outputs/example",
)
mesh = pipeline.extract_mesh(result, output_dir="outputs/example")
del result
pipeline.render_mesh_videos(mesh, output_dir="outputs/example")
```
