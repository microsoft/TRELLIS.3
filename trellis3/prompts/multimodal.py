"""Multimodal message templates shared by condition preprocessing."""
from dataclasses import dataclass
from typing import Optional


IMAGE_PLACEHOLDER_TEMPLATE = "Picture {}: <|vision_start|><|image_pad|><|vision_end|>"
ASSET_GENERATION_SYSTEM_PROMPT = (
    "Describe the target 3D asset by detailing its shape, proportions, "
    "materials, colors, textures, and spatial relationships from the user-provided inputs."
)
CHAT_TEMPLATE = (
    "<|im_start|>system\n"
    "{system_prompt}"
    "<|im_end|>\n"
    "<|im_start|>user\n{body}<|im_end|>\n"
    "<|im_start|>assistant\n"
)
MLLM_PROMPT_TEMPLATES = {
    "3d_asset_generation": CHAT_TEMPLATE.format(system_prompt=ASSET_GENERATION_SYSTEM_PROMPT, body="{}"),
}
for _name, _prompt in {
    "3d_completion": (
        "Describe the missing 3D block by detailing its boundaries, continuation surfaces, connections, "
        "materials, colors, textures, and spatial fit from the user-provided inputs."
    ),
    "3d_outpainting": (
        "Describe the 3D geometry to generate inside a target cube by detailing its shape, proportions, "
        "continuation surfaces, connections, and consistency with the user-provided inputs. "
        "Known geometry may be provided outside any subset of the six cube faces, including no faces. "
        "Maintain continuity with any supplied boundary geometry without assuming that all faces have known context."
    ),
    "3d_detail": (
        "Describe the target 3D asset with refined geometric detail from the user-provided inputs. "
        "Preserve its overall shape, proportions, silhouette, and part structure. "
        "Focus on surface relief, ridges, grooves, seams, and sharp features supported by the references, "
        "distinguishing geometry from color, texture, and lighting."
    ),
    "3d_detail_completion": (
        "Describe the refined 3D geometry inside the target region from the user-provided inputs. "
        "Focus on surface relief, ridges, grooves, seams, and sharp features, while preserving the asset's "
        "overall structure and continuity with the supplied surrounding geometry. "
        "Distinguish geometric detail from color, texture, and lighting."
    ),
    "part_generation": (
        "Describe the target 3D part by detailing its shape, proportions, connection interfaces, "
        "materials, colors, textures, and placement within the global 3D asset from the user-provided inputs."
        " Describe only the selected part, preserving its position and scale within the complete object."
    ),
}.items():
    MLLM_PROMPT_TEMPLATES[_name] = CHAT_TEMPLATE.format(system_prompt=_prompt, body="{}")


@dataclass(frozen=True)
class ResolvedPromptTemplate:
    template: str
    cache_key: str


def resolve_prompt_template(template: str, system_prompt: Optional[str]) -> ResolvedPromptTemplate:
    if system_prompt is not None:
        resolved = CHAT_TEMPLATE.format(system_prompt=system_prompt, body="{}")
        cache_key = f"system_prompt:{system_prompt}"
    elif template in MLLM_PROMPT_TEMPLATES:
        resolved = MLLM_PROMPT_TEMPLATES[template]
        cache_key = template
    else:
        raise ValueError(f"Unknown mllm_prompt_template {template!r}; expected one of {sorted(MLLM_PROMPT_TEMPLATES)}")
    if "{}" not in resolved:
        raise ValueError("mllm_prompt_template must contain a '{}' placeholder")
    return ResolvedPromptTemplate(resolved, cache_key)
