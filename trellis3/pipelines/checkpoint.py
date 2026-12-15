"""Load native distributed checkpoints or standalone EMA releases."""

import json
from pathlib import Path
import re


def resolve_checkpoint(run_dir, step=None):
    root = Path(run_dir).expanduser()
    if (root / "ckpts").is_dir() and (root / "config.json").is_file():
        releases = {}
        for path in (root / "ckpts").glob("denoiser_ema0.9999_step*.pt"):
            match = re.fullmatch(r"denoiser_ema0\.9999_step(\d+)\.pt", path.name)
            if match and path.is_file():
                releases[int(match[1])] = path
        if releases:
            selected = max(releases) if step is None else step
            if selected not in releases:
                raise FileNotFoundError(f"No EMA weights for step {selected} in {root}")
            config = json.loads((root / "config.json").read_text())
            return releases[selected], selected, _release_config(config, root)
    if (root / "complete.json").is_file():
        candidates = [root]
    elif root.is_dir():
        candidates = [
            path for path in root.iterdir()
            if path.is_dir() and re.fullmatch(r"step[0-9]{7,}", path.name)
            and (path / "complete.json").is_file()
        ]
    else:
        raise FileNotFoundError(f"Checkpoint directory does not exist: {root}")
    selected = []
    for path in candidates:
        marker = json.loads((path / "complete.json").read_text())
        value = marker.get("step")
        if type(value) is not int or value < 0:
            raise ValueError(f"Invalid checkpoint step: {path}")
        if path.name.startswith("step") and path.name != f"step{value:07d}":
            raise ValueError(f"Checkpoint directory and commit step disagree: {path}")
        if step is not None and value != step:
            continue
        if not (path / "config.json").is_file() or not (path / "state/.metadata").is_file():
            raise ValueError(f"Committed checkpoint is missing config or distributed state: {path}")
        selected.append((value, path))
    if not selected:
        raise FileNotFoundError(f"No complete native checkpoint for step {step!r} in {root}")
    selected_step, path = max(selected, key=lambda item: item[0])
    return path, selected_step, json.loads((path / "config.json").read_text())


def _release_config(config, root):
    dataset = (config["dataset"] if "dataset" in config else config["datasets"]["original"])["args"]
    trainer = config["trainer"]["args"]
    preprocessing = dict(dataset["multimodal_preprocessor"]["args"])
    extractor = dict(trainer["multimodal_feature_model"]["args"])
    extractor.pop("drop_mllm_prefix", None)
    for args in (preprocessing, extractor):
        for key in ("mllm_model_name", "dino_model_name"):
            name = args[key]
            local = root.parent / Path(name).name
            if local.is_dir():
                args[key] = str(local.resolve())
            elif name.startswith(("./", "../")):
                args[key] = str((root / name).resolve())
    return {
        "model": config["models"]["denoiser"],
        "dataset": {"args": {"image_size": dataset["multimodal_image_size"],
                             "preprocessor": preprocessing}},
        "preprocessor": {"args": {"feature_extractor": extractor,
                                  "normalization": dataset["normalization"],
                                  "vecfield_trunc": dataset["vecfield_trunc"]}},
        "trainer": {"args": trainer},
    }


def load_weights(model, path, checkpoint_type):
    if checkpoint_type not in ("ema", "raw"):
        raise ValueError("checkpoint_type must be 'ema' or 'raw'")
    if path.is_file():
        if checkpoint_type != "ema":
            raise ValueError("Standalone releases contain EMA weights only")
        import torch

        weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(weights, strict=True, assign=True)
        return
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import FileSystemReader

    branch = "ema" if checkpoint_type == "ema" else "model"
    tensors = {branch: model.state_dict()}
    dcp.load(tensors, storage_reader=FileSystemReader(Path(path) / "state"))
    model.load_state_dict(tensors[branch], strict=True)
