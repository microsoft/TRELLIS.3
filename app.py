"""Generate a mesh from text and/or ordered images."""

import argparse
from pathlib import Path
import secrets
import uuid

import gradio as gr

from trellis3.pipelines import Trellis3ShapeToolkit


def build_demo(toolkit, output_dir):
    def generate(message, resolution, seed, steps, cfg, ig, cfg_rescale, rescale_t,
                 cfg_min, cfg_max, ig_min, ig_max):
        message = message or {}
        images = message.get("files") or []
        prompt = (message.get("text") or "").strip()
        if not prompt and not images:
            raise gr.Error("Enter a description or upload an image.")
        if len(images) > 16:
            raise gr.Error("Upload at most 16 images.")
        if cfg_min > cfg_max or ig_min > ig_max:
            raise gr.Error("Each guidance interval must have a lower bound <= its upper bound.")
        seed = secrets.randbits(32) if seed == -1 else int(seed)
        folder = Path(output_dir) / uuid.uuid4().hex
        result = toolkit.generate(
            images, prompt=prompt, resolution=int(resolution), seed=seed, output_dir=folder,
            steps=int(steps), guidance_strength=cfg, internal_guidance_strength=ig,
            guidance_rescale=cfg_rescale, rescale_t=rescale_t,
            guidance_interval=(cfg_min, cfg_max), internal_guidance_interval=(ig_min, ig_max),
        )
        if result["metadata"]["camera_failure"] is not None:
            gr.Warning("Camera calibration failed. Used full images with local self-attention.")
        mesh = toolkit.extract_mesh(result, output_dir=folder)
        del result
        videos = toolkit.render_mesh_videos(mesh, output_dir=folder, num_views=48, fps=24)
        return videos["white_ao"], videos["normal"], mesh.metadata["mesh_path"], f"Seed: {seed}"

    with gr.Blocks(title="TRELLIS.3") as demo:
        gr.Markdown("# TRELLIS.3")
        with gr.Row():
            with gr.Column(scale=2):
                message = gr.MultimodalTextbox(
                    label="Text and images", placeholder="Describe an object or add views of it...",
                    file_count="multiple", file_types=["image"], lines=4, submit_btn=False,
                )
                resolution = gr.Radio([512, 1024, 2048], value=1024, label="Resolution")
                with gr.Accordion("Advanced", open=False):
                    seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0,
                                     minimum=-1, maximum=2**32 - 1)
                    steps = gr.Slider(1, 100, value=12, step=1, label="Steps per stage")
                    cfg = gr.Slider(0, 30, value=3, step=0.1, label="CFG strength")
                    ig = gr.Slider(0, 30, value=2.5, step=0.1, label="Internal guidance (IG)")
                    cfg_rescale = gr.Slider(0, 1, value=0, step=0.01, label="CFG rescale")
                    rescale_t = gr.Number(label="Rescale T", minimum=0.01, maximum=100,
                                          value=getattr(toolkit, "default_rescale_t", 5.0))
                    with gr.Row():
                        cfg_min = gr.Slider(0, 1, value=0.6, step=0.01, label="CFG min t")
                        cfg_max = gr.Slider(0, 1, value=1, step=0.01, label="CFG max t")
                    with gr.Row():
                        ig_min = gr.Slider(0, 1, value=0.3, step=0.01, label="IG min t")
                        ig_max = gr.Slider(0, 1, value=1, step=0.01, label="IG max t")
                run = gr.Button("Generate", variant="primary")
                download = gr.DownloadButton("Download PLY")
                status = gr.Markdown()
            with gr.Column(scale=3):
                with gr.Tab("Shape"):
                    shape = gr.Video(show_label=False, autoplay=True, loop=True, interactive=False)
                with gr.Tab("Normals"):
                    normals = gr.Video(show_label=False, autoplay=True, loop=True, interactive=False)
        run.click(generate, [message, resolution, seed, steps, cfg, ig, cfg_rescale, rescale_t,
                             cfg_min, cfg_max, ig_min, ig_max],
                  [shape, normals, download, status], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="Path to a TRELLIS.3 checkpoint directory containing configuration and weights")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    toolkit = Trellis3ShapeToolkit.from_checkpoint(args.checkpoint, device="cuda:0")
    build_demo(toolkit, args.output_dir).queue(max_size=8).launch(
        server_name="127.0.0.1", server_port=args.port, share=False
    )
