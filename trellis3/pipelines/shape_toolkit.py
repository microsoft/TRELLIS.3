"""Native-checkpoint text/image generation, sparse meshing and turntable exports."""

from contextlib import ExitStack, nullcontext
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import _shape_sampling as sampling
from ._shape_sampling import PreparedShapeImages
from .checkpoint import load_weights, resolve_checkpoint


class Trellis3ShapeToolkit(sampling.Trellis3ShapeToolkit):
    @classmethod
    def from_checkpoint(cls, run_dir, step=None, checkpoint_type="ema", device="cuda",
                        dtype=torch.bfloat16, offload_feature_extractor=True):
        from .. import models

        path, step, config = resolve_checkpoint(run_dir, step)
        spec = config["model"]
        if spec["name"] != "VoxelFlowMMEncoderDecoderModel":
            raise ValueError("Inference requires a native VoxelFlowMMEncoderDecoderModel")
        args = dict(spec["args"])
        if not path.is_file() and (args.get("use_spatial_condition") or args.get("use_spatial_point_condition")):
            raise ValueError("This inference entry supports semantic generation checkpoints only")
        args.pop("use_checkpoint", None)
        args.pop("sac_mode", None)
        model = getattr(models, spec["name"])(**args).eval()
        load_weights(model, path, checkpoint_type)
        model.convert_to(dtype)
        model.to(device)
        field = config["preprocessor"]["args"]
        trainer = config["trainer"]["args"]
        std = float(field.get("vecfield_std", 3.0))
        instance = cls(
            model, device=device, normalization=field.get("normalization", {"mean": [0.0] * 4, "std": [std] * 4}),
            trunc_voxels=field.get("vecfield_trunc", 8.0),
            sigma_min=trainer.get("sigma_min", 1e-5), pred_type="x_0",
            condition_size=config["dataset"]["args"].get("image_size", 1024),
            prompt_template=config["dataset"]["args"].get("prompt_template", "3d_asset_generation"),
            offload_feature_extractor=offload_feature_extractor,
        )
        instance.config = config
        instance.default_rescale_t = float(trainer.get("t_shift", 5.0))
        instance.checkpoint_metadata = {
            "path": str(path.resolve()), "step": step, "checkpoint_type": checkpoint_type,
            "format": "standalone_ema" if path.is_file() else "native_distributed_checkpoint",
        }
        return instance

    def generate(self, images=None, *, prompt="", resolution=1024, seed=0, output_dir=None,
                 **sampling_params):
        prepared = self.preprocess_images(images, rembg=True) if images else None
        return self.sample(
            prepared, prompt=prompt, resolution=resolution, seed=seed, output_dir=output_dir,
            local_attention=resolution >= 1024, low_vram=True,
            crop_sampling=prepared is not None and resolution >= 1024,
            crop_condition_mode="global-local", crop_paired_geometry=False,
            **sampling_params,
        )

    @torch.no_grad()
    def sample(self, images=None, *, prompt="", cond=None, resolution=512, stages=None,
               steps=12, seed=0, guidance_strength=3.0, internal_guidance_strength=2.5,
               guidance_interval=(0.6, 1.0), internal_guidance_interval=(0.3, 1.0),
               guidance_rescale=0.0, rescale_t=None, low_vram=True,
               voxel_chunk_size=1024, guidance_chunk_size=1024, local_attention=False,
               window_size=32, window_batch_size=4, crop_sampling=False,
               crop_condition_mode="local", crop_paired_geometry=True, crop_padding=0.0,
               outside_policy="pad", compile_blocks=False, compile_backend="inductor",
               compile_dynamic=True, capture_diagnostics=False, solve_cameras=False,
               attention_layer=13, output_device="cpu", output_dir=None, verbose=True):
        from ..modules.sparse import SparseTensor

        plan = self._stages(resolution, stages, steps)
        if output_device not in ("cpu", "model"):
            raise ValueError("output_device must be 'cpu' or 'model'")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for name, value in (("CFG", guidance_strength), ("IG", internal_guidance_strength)):
            if not torch.isfinite(torch.tensor(value)) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not 0 <= guidance_rescale <= 1:
            raise ValueError("guidance_rescale must be in [0, 1]")
        for interval in (guidance_interval, internal_guidance_interval):
            if len(interval) != 2 or not 0 <= interval[0] <= interval[1] <= 1:
                raise ValueError("Guidance intervals must be ordered within [0, 1]")
        rescale_t = getattr(self, "default_rescale_t", 5.0) if rescale_t is None else rescale_t
        if not torch.isfinite(torch.tensor(rescale_t)) or rescale_t <= 0:
            raise ValueError("rescale_t must be positive and finite")
        sampling._positive(voxel_chunk_size, "voxel_chunk_size")
        sampling._positive(guidance_chunk_size, "guidance_chunk_size")
        if cond is not None and (not isinstance(cond, (list, tuple)) or len(cond) != 1):
            raise ValueError("cond must contain exactly one sample")
        prepared = self.preprocess_images(images) if images is not None else None
        if crop_sampling:
            if (prepared is None or resolution < 1024 or 512 not in [item[0] for item in plan]
                    or window_size != 32 or attention_layer != 13 or not self.offload_features):
                raise ValueError("Crop needs images, a 512 stage, output >=1024, window32, layer13 and encoder offload")
            if crop_condition_mode == "global-local" and crop_paired_geometry and len(prepared.images) % 2:
                raise ValueError("Global-local requires ordered appearance/geometry pairs")
        if prepared is None and (capture_diagnostics or solve_cameras):
            raise ValueError("Camera diagnostics require images")
        if crop_sampling or capture_diagnostics or solve_cameras:
            attention_layer = sampling._positive(attention_layer, "attention_layer")
            if attention_layer > len(self.model.blocks) or not getattr(
                sampling._unwrap(self.model.blocks[attention_layer - 1]), "use_gated_attention", False
            ):
                raise ValueError("Camera diagnostics require an existing gated-attention layer")
        if prepared is None and cond is None and not str(prompt).strip():
            raise ValueError("Provide images or a text prompt")
        with self._exclusive():
            if cond is None or crop_sampling:
                self._ensure_conditioner()
            tensors = prepared.tensors if prepared is not None else ()
            dynamic = cond is None and bool(getattr(
                getattr(self.conditioner, "preprocessor", None), "dino_dynamic_resolution", False
            ))
            local = sampling._LocalAttention(
                self.model, window_size=window_size, window_batch_size=window_batch_size
            ) if local_attention else None
            crop = sampling._CropAttention(
                self, prepared, window_size=window_size, padding=crop_padding,
                outside_policy=outside_policy, condition_mode=crop_condition_mode,
                paired_geometry=crop_paired_geometry,
            ) if crop_sampling else None
            compiled = sampling._CompiledBlocks(
                self.model, backend=compile_backend, dynamic=compile_dynamic
            ) if compile_blocks else None
            diagnostics, cameras, records = None, [], []
            camera_failure = None
            condition, negative = cond, [None]
            with sampling._isolated_rng(self.device, seed), ExitStack() as stack:
                for scope in (local, compiled):
                    if scope is not None:
                        stack.enter_context(scope)
                stack.enter_context(self.model.kv_cache())
                samples, coords = None, sampling._dense_coords(8, self.device)
                for index, (size, band, count) in enumerate(plan):
                    latent = size // 16
                    if index:
                        previous = plan[index - 1][0]
                        coords = sampling._refine_coords(
                            samples, previous, previous // 16, latent, band,
                            self.normalization, self.trunc_voxels,
                        )
                        if crop is not None and size >= 1024:
                            if dynamic:
                                self._clear_condition_cache(self.model)
                                condition = None
                            crop.prepare(coords, cameras, prompt, latent)
                        samples = None
                    noise = SparseTensor(
                        feats=torch.randn(len(coords), 16**3 * 4, device=self.device), coords=coords
                    )
                    if condition is None or dynamic:
                        self._clear_condition_cache(self.model)
                        condition = self._encode_condition(tensors, prompt, latent)
                    samples = sampling._sample_stage(
                        self.model, noise, condition, sigma_min=self.sigma_min, pred_type=self.pred_type,
                        resolution=size, steps=count, rescale_t=rescale_t,
                        guidance_strength=guidance_strength, guidance_interval=guidance_interval,
                        internal_guidance_strength=internal_guidance_strength,
                        internal_guidance_interval=internal_guidance_interval,
                        guidance_rescale=guidance_rescale, low_vram=low_vram,
                        voxel_chunk_size=voxel_chunk_size, guidance_chunk_size=guidance_chunk_size,
                        negative_condition=negative, verbose=verbose,
                    )
                    del noise
                    records.append({
                        "resolution": size, "latent_resolution": latent, "band_width": band,
                        "steps": count, "tokens": len(coords),
                    })
                    wants_camera = crop is not None and size == 512
                    wants_final = index == len(plan) - 1 and (capture_diagnostics or solve_cameras) and crop is None
                    if wants_camera or wants_final:
                        with sampling._isolated_rng(self.device), (
                            compiled.eager() if compiled is not None else nullcontext()
                        ):
                            diagnostics = self._capture_attention(
                                samples, condition, latent, attention_layer, 32
                            )
                            if wants_camera or solve_cameras:
                                import cv2
                                import numpy as np

                                try:
                                    cameras = self.solve_attention_cameras(
                                        diagnostics, prepared, max_points=256, seed=seed
                                    )
                                except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                                    if not wants_camera:
                                        raise
                                    camera_failure = str(exc)
                                    crop = None
                                if crop is not None:
                                    # Install crop hooks only after all views have calibrated.
                                    stack.enter_context(crop)
                if crop is not None and (crop.live_kv or crop.cross_calls != crop.positive_calls * len(crop.blocks)):
                    raise RuntimeError("Crop attention lifetime invariant failed")
                metadata = {
                    "checkpoint": dict(self.checkpoint_metadata), "seed": seed, "prompt": str(prompt),
                    "stages": records, "local_attention": local_attention, "crop_sampling": crop is not None,
                    "camera_failure": camera_failure,
                    "image_count": len(tensors), "attention": list(local.records) if local else [],
                    "crops": list(crop.records) if crop else [], "normalization": deepcopy(self.normalization),
                    "trunc_voxels": self.trunc_voxels, "rescale_t": rescale_t, "saved_tensors": False,
                    "guidance_strength": guidance_strength, "guidance_interval": list(guidance_interval),
                    "internal_guidance_strength": internal_guidance_strength,
                    "internal_guidance_interval": list(internal_guidance_interval),
                    "guidance_rescale": guidance_rescale, "low_vram": bool(low_vram),
                    "compile_blocks": bool(compile_blocks), "voxel_chunk_size": voxel_chunk_size,
                    "guidance_chunk_size": guidance_chunk_size,
                    "window_size": window_size, "window_batch_size": window_batch_size,
                    "crop_condition_mode": crop_condition_mode if crop else None,
                }
                if output_device == "cpu":
                    samples = SimpleNamespace(
                        feats=samples.feats.detach().cpu(), coords=samples.coords.detach().cpu(),
                        shape=samples.shape, device=torch.device("cpu"),
                    )
            result = {
                "samples": samples, "resolution": plan[-1][0], "latent_resolution": plan[-1][0] // 16,
                "images": prepared.images if prepared is not None else (), "prepared": prepared,
                "cameras": cameras, "diagnostics": diagnostics, "metadata": metadata,
            }
            if output_dir is not None:
                folder = Path(output_dir)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "sample_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
            return result

    def extract_mesh(self, result, *, level=1.0, prepare_chunk_blocks=64, cleanup=True,
                     target_num_faces=1_000_000, max_hole_perimeter=0.2,
                     keep_largest_component=True, output_dir=None):
        from .geometry import extract_mesh

        with self._lock:
            return extract_mesh(
                result, device=self.device, level=level, prepare_chunk_blocks=prepare_chunk_blocks,
                cleanup=cleanup, target_num_faces=target_num_faces,
                max_hole_perimeter=max_hole_perimeter, keep_largest_component=keep_largest_component,
                output_dir=output_dir,
            )

    def render_mesh_videos(self, mesh, *, output_dir, resolution=512, num_views=16, fps=15):
        from .geometry import render_mesh_videos

        with self._lock:
            return render_mesh_videos(
                mesh, output_dir=output_dir, resolution=resolution, num_views=num_views, fps=fps
            )
