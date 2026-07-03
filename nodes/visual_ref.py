"""Krea2 visual-reference conditioning nodes.

These nodes intentionally reuse ComfyUI's loaded Krea2 CLIP wrapper instead of
copying the Krea2/Qwen3-VL text encoder implementation.
"""

from __future__ import annotations

import json
import math
import numbers
from typing import Any


EXPECTED_KREA2_FEATURE_WIDTH = 12 * 2560
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
KREA2_SYSTEM_PROMPT = (
    "Describe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:"
)
VISUAL_REFERENCE_SYSTEM_PROMPT = (
    "Use attached images only as visual style references for the user's generation prompt. "
    "The generation prompt is the only source of subject matter. Preserve transferable medium, "
    "lighting, color, texture, edge quality, rendering language, and mood. For photographic "
    "references, keep real-camera photographic realism, natural optics, material realism, and "
    "physically plausible light. Do not copy reference subjects, identities, text, logos, poses, "
    "people, backgrounds, spatial layout, or exact object composition. If the prompt does not ask "
    "for people, do not include people from the reference image."
)

STYLE_TEXT_MAX_TOKENS = 220
STYLE_FUSION_MAX_TOKENS = 320
STYLE_TEXT_SEED = 1
VISUAL_STYLE_REFERENCE_INSTRUCTION = (
    "Use the reference image only as a visual style and original-medium reference. "
    "Infer the actual medium from the image itself and preserve that medium faithfully. "
    "For photographic references, keep real-camera photographic realism, photographic lighting, "
    "lens softness, natural optics, material realism, color response, texture, and mood. "
    "The final image should preserve real camera photographic appearance. "
    "For non-photographic references, preserve the visible rendering language, edge quality, "
    "simplification level, color treatment, shading style, texture, lighting, and overall mood. "
    "Do not add unrelated stylization that is not visible in the reference image. Do not copy "
    "the reference subject, identity, text, logos, pose, scene layout, or exact object layout. "
    "Reference-only content is prohibited in the final image unless the generation prompt asks "
    "for it explicitly; transfer medium, palette, lighting, edges, texture, and mood only."
)


def _shape_list(value: Any) -> list[int] | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        return [int(v) for v in shape]
    except TypeError:
        return list(shape)


def _feature_width(value: Any) -> int | None:
    shape = _shape_list(value)
    if not shape:
        return None
    return shape[-1]


def _sequence_length(value: Any) -> int | None:
    shape = _shape_list(value)
    if shape is None or len(shape) < 2:
        return None
    return shape[1]


def _class_name(value: Any) -> str:
    if value is None:
        return "None"
    return value.__class__.__name__


def _require_krea2_clip(clip: Any) -> None:
    if clip is None:
        raise RuntimeError("Krea2 Visual Reference Encode requires a CLIP input, got None.")

    missing = [name for name in ("tokenize", "encode_from_tokens_scheduled") if not hasattr(clip, name)]
    if missing:
        raise RuntimeError(
            "Krea2 Visual Reference Encode requires a ComfyUI CLIP object with "
            f"{', '.join(missing)}."
        )

    tokenizer_name = _class_name(getattr(clip, "tokenizer", None))
    model_name = _class_name(getattr(clip, "cond_stage_model", None))
    if "Krea2" not in tokenizer_name and "Krea2" not in model_name:
        raise RuntimeError(
            "Krea2 Visual Reference Encode requires CLIPLoader type 'krea2' with "
            "the Qwen3-VL-4B Krea2 text encoder. "
            f"Got tokenizer={tokenizer_name}, cond_stage_model={model_name}."
        )


def _visual_reference_strength_instruction(strength: float) -> str:
    strength = max(0.0, min(1.0, float(strength)))
    if strength >= 0.95:
        return (
            "This is maximum visual reference strength: make the reference image strongly determine "
            "the overall visual appearance, medium, lighting, color atmosphere, material texture, "
            "depth cues, surface finish, and photographic realism while still following the generation prompt."
        )
    if strength >= 0.7:
        return (
            "Use the reference image as a strong visual influence for medium, lighting, color, "
            "texture, depth cues, photographic realism, and mood while preserving the requested subject."
        )
    if strength >= 0.35:
        return "Use the reference image as a clear but secondary visual influence."
    return "Use the reference image as a subtle visual influence."


def _vision_blocks(reference_count: int) -> str:
    count = max(1, int(reference_count))
    return "\n".join(VISION_BLOCK for _ in range(count))


def _build_krea2_visual_template(prompt: str, placement: str, strength: float = 1.0, reference_count: int = 1, extra_guidance: str = "") -> str:
    clean_prompt = prompt.strip()
    visual_blocks = _vision_blocks(reference_count)
    guidance = f"{VISUAL_STYLE_REFERENCE_INSTRUCTION} {_visual_reference_strength_instruction(strength)}"
    extra_guidance = str(extra_guidance or "").strip()
    if extra_guidance:
        guidance = f"{guidance} {extra_guidance}"

    if placement == "before_prompt":
        user_content = (
            f"{visual_blocks}\n"
            f"Reference style guidance: {guidance}\n"
            f"Generation prompt: {clean_prompt}"
        )
    elif placement == "after_prompt":
        user_content = (
            f"Generation prompt: {clean_prompt}\n"
            f"{visual_blocks}\n"
            f"Reference style guidance: {guidance}"
        )
    else:
        raise ValueError(f"Unsupported placement: {placement}")

    return (
        f"<|im_start|>system\n{VISUAL_REFERENCE_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _style_extraction_prompt(custom_instruction: str = "") -> str:
    custom_instruction = (custom_instruction or "").strip()
    if custom_instruction:
        return custom_instruction
    return (
        "Analyze the attached image only for transferable visual style, not depicted content. "
        "Do not name or describe the subject, identity, object types, pose, setting, text, logos, or composition. "
        "Use concrete visible style atoms. Avoid generic words such as high quality, clean, nice, detailed, realistic, or beautiful "
        "unless they are tied to specific optics, materials, edges, lighting, or surface treatment. "
        "Output concise English notes using exactly these labels: "
        "medium: signature_cues: line_shape: palette: lighting: shading_rendering: texture_surface: detail_density: mood: negative_subjects: "
        "signature_cues must contain 3-6 distinctive transferable visual anchors and no subject nouns. "
        "If the image is photographic, say photographic and identify concrete optics, exposure, depth of field, light behavior, and material rendering. "
        "If illustrated, name the specific visible medium and rendering language. "
        "negative_subjects should list broad content categories to avoid, not style words. Do not include bullet points or explanations outside these labels."
    )


def _scalar_float(value: Any) -> float:
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _rgb_to_hex(rgb: list[float]) -> str:
    channels = [max(0, min(255, int(round(channel * 255)))) for channel in rgb]
    return "#" + "".join(f"{channel:02x}" for channel in channels)


def _extract_palette_hint(image: Any, max_samples: int = 4096) -> str:
    shape = _shape_list(image)
    if shape is None or len(shape) < 3:
        return ""

    try:
        tensor = image
        if hasattr(tensor, "detach"):
            tensor = tensor.detach()
        if hasattr(tensor, "float"):
            tensor = tensor.float()
        if len(shape) == 4:
            tensor = tensor[0]

        tensor_shape = _shape_list(tensor)
        if tensor_shape is None or len(tensor_shape) < 3 or int(tensor_shape[-1]) < 3:
            return ""

        rgb = tensor[..., :3].reshape(-1, 3)
        rgb_shape = _shape_list(rgb)
        if not rgb_shape or int(rgb_shape[0]) <= 0:
            return ""

        sample_count = int(rgb_shape[0])
        if sample_count > max_samples:
            step = max(1, math.ceil(sample_count / max_samples))
            rgb = rgb[::step]
            sample_count = int(_shape_list(rgb)[0])

        if hasattr(rgb, "clamp"):
            rgb = rgb.clamp(0.0, 1.0)

        mean = rgb.mean(dim=0)
        luma = rgb.mean(dim=1)
        channel_max = rgb.max(dim=1).values
        channel_min = rgb.min(dim=1).values
        saturation = _scalar_float((channel_max - channel_min).mean())
        contrast = _scalar_float(luma.std(unbiased=False)) if sample_count > 1 else 0.0
        brightness = _scalar_float(luma.mean())
        mean_rgb = [_scalar_float(mean[index]) for index in range(3)]
    except Exception:
        return ""

    warmth_value = mean_rgb[0] - mean_rgb[2]
    warmth = "warm" if warmth_value > 0.08 else "cool" if warmth_value < -0.08 else "neutral"
    brightness_name = "bright" if brightness > 0.68 else "dark" if brightness < 0.32 else "mid-tone"
    saturation_name = (
        "muted/desaturated"
        if saturation < 0.12
        else "high-saturation"
        if saturation > 0.35
        else "moderate saturation"
    )
    contrast_name = "low contrast" if contrast < 0.16 else "high contrast" if contrast > 0.28 else "soft contrast"

    return (
        "algorithmic palette hint: "
        f"{warmth}, {brightness_name}, {saturation_name}, {contrast_name}, "
        f"average color {_rgb_to_hex(mean_rgb)}"
    )


def _combine_style_text(style_text: str, palette_hint: str) -> str:
    clean_style = " ".join(str(style_text or "").replace("\r", " ").replace("\n", " ").split())
    clean_palette = " ".join(str(palette_hint or "").replace("\r", " ").replace("\n", " ").split())
    if clean_style and clean_palette:
        return f"{clean_style}; {clean_palette}"
    return clean_style or clean_palette


def _image_batch_items(image: Any) -> list[Any]:
    shape = _shape_list(image)
    if shape is None or len(shape) != 4 or int(shape[0]) <= 1:
        return [image]

    try:
        return [image[index:index + 1] for index in range(int(shape[0]))]
    except Exception:
        return [image]


def _combine_reference_texts(items: list[str]) -> str:
    cleaned = []
    for index, item in enumerate(items):
        text = " ".join(str(item or "").replace("\r", " ").replace("\n", " ").split())
        if text:
            cleaned.append((index + 1, text))

    if not cleaned:
        return ""
    if len(cleaned) == 1 and len(items) == 1:
        return cleaned[0][1]
    return " | ".join(f"reference {index}: {text}" for index, text in cleaned)


def _style_fusion_prompt(style_text_raw: str, palette_hint: str) -> str:
    return (
        "Synthesize one strong style lock for image generation from these visual references. "
        "Keep the final generation subject completely separate from style. Do not copy people, faces, poses, rooms, artworks, objects, text, logos, or exact composition. "
        "Do not average the references into a neutral style. Choose a style hierarchy: one primary visual carrier plus secondary accents from the other references. "
        "Preserve at least one concrete non-subject style cue from every reference. When references conflict, resolve by hierarchy rather than compromise. "
        "Use approximate recipe weights that sum to 100 percent, with the primary carrier normally 45-60 percent. "
        "Keep memorable accent colors, graphic geometry, line/edge language, brushwork, render material, paper or surface grain, optics, lighting behavior, and simplification level. "
        "Never output generic balanced, clean, high-quality, neutral, realistic, or mixed style unless followed by concrete retained cues. "
        "Output exactly one compact English line with these fields: "
        "Style lock: <primary carrier>; style recipe: <weighted cues by reference>; hierarchy: <dominant rendering + secondary accents>; palette: <specific colors and contrast>; "
        "line_shape: <edges/forms>; lighting_texture: <light + surface>; mood: <mood>; avoid: <content categories>."
        "\n\n"
        f"Extracted style references:\n{style_text_raw}\n\n"
        f"Palette hints:\n{palette_hint}"
    )


def _fuse_style_text(clip: Any, style_text_raw: str, palette_hint: str, reference_count: int) -> str:
    fallback = _combine_style_text(style_text_raw, palette_hint)
    if reference_count <= 1 or not style_text_raw.strip():
        return fallback

    fusion_tokens = clip.tokenize(_style_fusion_prompt(style_text_raw, palette_hint))
    generated = clip.generate(
        fusion_tokens,
        do_sample=False,
        max_length=STYLE_FUSION_MAX_TOKENS,
        temperature=0.2,
        top_k=1,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.05,
        seed=STYLE_TEXT_SEED + reference_count,
        presence_penalty=0.0,
    )
    fused = _decode_generated_text(clip, generated)
    return fused or fallback


def _extract_style_text_from_images(clip: Any, style_images: list[Any], custom_instruction: str = "") -> tuple[str, str, list[str], list[str]]:
    style_text_raw_items = []
    palette_hint_items = []
    analysis_prompt = _style_extraction_prompt(custom_instruction)

    for index, style_image in enumerate(style_images):
        analysis_tokens = clip.tokenize(analysis_prompt, images=[style_image])
        generated = clip.generate(
            analysis_tokens,
            do_sample=False,
            max_length=STYLE_TEXT_MAX_TOKENS,
            temperature=0.2,
            top_k=1,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.05,
            seed=STYLE_TEXT_SEED + index,
            presence_penalty=0.0,
        )
        style_text_raw_items.append(_decode_generated_text(clip, generated))
        palette_hint_items.append(_extract_palette_hint(style_image))

    style_text_raw = _combine_reference_texts(style_text_raw_items)
    palette_hint = _combine_reference_texts(palette_hint_items)
    return style_text_raw, palette_hint, style_text_raw_items, palette_hint_items


def _style_strength_phrase(strength: float) -> str:
    if strength < 0.35:
        return "Use the style lock only as light accents in palette and texture, with the prompt fully dominant."
    if strength < 0.7:
        return "Transfer the style lock visibly to palette, lighting, surface texture, edge treatment, optics, and material rendering while keeping the prompt subject dominant."
    return "Treat the style lock as the mandatory rendering language for all prompt elements, while preserving only the prompt subject and composition."


def _decode_generated_text(clip: Any, generated: Any) -> str:
    if not hasattr(clip, "decode"):
        raise RuntimeError("Krea2 Style Prompt Encode requires a CLIP object with decode(...).")

    value = generated
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    if isinstance(value, list) and value and hasattr(value[0], "item"):
        value = [int(v.item()) for v in value]

    text = clip.decode(value)
    return str(text).strip()


def _build_text_style_prompt(prompt: str, style_text: str, strength: float) -> str:
    clean_prompt = prompt.strip()
    clean_style = " ".join(str(style_text).replace("\r", " ").replace("\n", " ").split())
    if not clean_style:
        return clean_prompt
    return (
        f"Generation content prompt: {clean_prompt}\n\n"
        "TRANSFERABLE STYLE LOCK:\n"
        f"{clean_style}\n\n"
        f"Style strength: {_style_strength_phrase(strength)}\n"
        "Mandatory style-transfer instruction: render every requested subject and scene element through this style lock. "
        "Do not merely mention the style; execute it as the rendering specification. "
        "The style lock controls medium, edge language, palette, lighting, shading, texture, detail density, optics, material rendering, and mood. "
        "It does not control subject matter, identity, object choice, pose, setting, text, logo, layout, or composition. "
        "Convert all reference subjects into lighting, palette, composition mood, and surface treatment only."
    )

def _count_visual_placeholders(tokens: Any) -> int | None:
    if not isinstance(tokens, dict):
        return None

    count = 0
    for batches in tokens.values():
        for row in batches:
            for item in row:
                token = item[0] if isinstance(item, tuple) and len(item) > 0 else item
                if isinstance(token, dict) and token.get("type") == "image":
                    count += 1
    return count


def _first_token_row(tokens: Any) -> list[Any] | None:
    if not isinstance(tokens, dict):
        return None
    for batches in tokens.values():
        if batches:
            return batches[0]
    return None


def _token_value(item: Any) -> Any:
    return item[0] if isinstance(item, tuple) and len(item) > 0 else item


def _krea2_template_end(row: list[Any]) -> int | None:
    count_im_start = 0
    template_end = -1
    for index, item in enumerate(row):
        token = _token_value(item)
        if not hasattr(token, "shape") and isinstance(token, numbers.Integral):
            if int(token) == 151644 and count_im_start < 2:
                template_end = index
                count_im_start += 1

    if count_im_start < 2 or template_end < 0:
        return None

    if len(row) > template_end + 3:
        if _token_value(row[template_end + 1]) == 872 and _token_value(row[template_end + 2]) == 198:
            template_end += 3
    return template_end


def _estimate_qwen3vl_image_token_count(image: Any) -> int | None:
    shape = _shape_list(image)
    if shape is None or len(shape) < 4:
        return None

    height = int(shape[1])
    width = int(shape[2])
    if height <= 0 or width <= 0:
        return None

    patch_size = 16
    merge_size = 2
    factor = patch_size * merge_size
    min_pixels = 3136
    max_pixels = 12845056

    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor

    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor

    grid_h = h_bar // patch_size
    grid_w = w_bar // patch_size
    return (grid_h // merge_size) * (grid_w // merge_size)


def _effective_reference_strength(strength: float) -> float:
    strength = max(0.0, min(1.0, float(strength)))
    return strength ** 2.5


def _text_visual_reference_strength(strength: float) -> float:
    strength = max(0.0, min(1.0, float(strength)))
    return strength * 0.54

def _estimate_visual_span(tokens: Any, image: Any) -> tuple[int, int] | None:
    row = _first_token_row(tokens)
    if row is None:
        return None

    image_index = None
    for index, item in enumerate(row):
        token = _token_value(item)
        if isinstance(token, dict) and token.get("type") == "image":
            image_index = index
            break
    if image_index is None:
        return None

    template_end = _krea2_template_end(row)
    if template_end is None:
        return None

    visual_size = _estimate_qwen3vl_image_token_count(image)
    if visual_size is None or visual_size <= 0:
        return None

    start = max(0, image_index - template_end)
    return (start, visual_size)



def _copy_conditioning_with_metadata(conditioning: Any, metadata: dict[str, Any], strength: float = 1.0) -> list[list[Any]]:
    if not isinstance(conditioning, list):
        raise RuntimeError(
            "Krea2 Visual Reference Encode expected ComfyUI CONDITIONING as a list, "
            f"got {type(conditioning).__name__}."
        )

    copied = []
    for index, item in enumerate(conditioning):
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise RuntimeError(f"Invalid conditioning item at index {index}: expected [tensor, metadata].")

        cond = item[0]
        width = _feature_width(cond)
        if width != EXPECTED_KREA2_FEATURE_WIDTH:
            raise RuntimeError(
                "Krea2 Visual Reference Encode produced conditioning with feature width "
                f"{width}; expected {EXPECTED_KREA2_FEATURE_WIDTH}. "
                "Load the text encoder with CLIPLoader type 'krea2'."
            )

        keys = dict(item[1] or {})
        keys["strength"] = strength
        keys["krea2_visual_ref"] = dict(metadata)
        copied.append([cond, keys])

    if not copied:
        raise RuntimeError("Krea2 Visual Reference Encode produced empty conditioning.")
    return copied


def _merge_native_and_visual_conditioning(native_conditioning: Any, visual_conditioning: list[list[Any]]) -> list[list[Any]]:
    if not isinstance(native_conditioning, list):
        return visual_conditioning

    merged = []
    for item in native_conditioning:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        keys = dict(item[1] or {})
        keys["strength"] = 1.0
        keys["krea2_visual_ref_native_text"] = True
        merged.append([item[0], keys])

    merged.extend(visual_conditioning)
    return merged or visual_conditioning

class Krea2VisualReferenceEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "a ceramic teapot on a wooden table",
                    },
                ),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "placement": (["before_prompt", "after_prompt"], {"default": "before_prompt"}),
                "style_text_mode": (
                    ["auto_style_text_only", "auto_style_text_and_visual", "visual_only"],
                    {"default": "auto_style_text_only"},
                ),
            },
            "optional": {
                "style_image": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "encode"
    CATEGORY = "Krea2/VisualRef"
    DESCRIPTION = "Experimental Krea2 Qwen3-VL style-text plus visual-token reference conditioning."

    def encode(
        self,
        clip,
        prompt,
        strength,
        placement="before_prompt",
        style_text_mode="auto_style_text_only",
        style_image=None,
    ):
        strength = max(0.0, min(1.0, float(strength)))
        effective_strength = _effective_reference_strength(strength)
        if style_image is None or effective_strength <= 0:
            if clip is None:
                raise RuntimeError(
                    "ERROR: clip input is invalid: None\n\n"
                    "If the clip is from a checkpoint loader node your checkpoint "
                    "does not contain a valid clip or text encoder model."
                )
            tokens = clip.tokenize(prompt)
            return (clip.encode_from_tokens_scheduled(tokens),)

        if not str(prompt or "").strip():
            raise RuntimeError(
                "Krea2 Visual Reference Encode requires a non-empty generation prompt "
                "when style_image is connected. The reference image is only a style source; "
                "without a prompt, Krea2 may follow the reference content or its own visual priors."
            )

        _require_krea2_clip(clip)

        style_images = _image_batch_items(style_image)
        style_text = ""
        style_text_raw = ""
        style_text_raw_items = []
        palette_hint = ""
        palette_hint_items = []
        conditioning_prompt = prompt
        if style_text_mode in ("auto_style_text_only", "auto_style_text_and_visual"):
            missing = [name for name in ("generate", "decode") if not hasattr(clip, name)]
            if missing:
                raise RuntimeError(
                    "Krea2 Visual Reference Encode style-text mode requires a Krea2/Qwen3-VL "
                    f"CLIP object with {', '.join(missing)}."
                )
            style_text_raw, palette_hint, style_text_raw_items, palette_hint_items = _extract_style_text_from_images(
                clip,
                style_images,
            )
            style_text = _fuse_style_text(clip, style_text_raw, palette_hint, len(style_images))
            conditioning_prompt = _build_text_style_prompt(prompt, style_text, strength)
        elif style_text_mode != "visual_only":
            raise ValueError(f"Unsupported style_text_mode: {style_text_mode}")

        native_conditioning = None
        if style_text_mode in ("auto_style_text_only", "auto_style_text_and_visual"):
            native_tokens = clip.tokenize(conditioning_prompt)
            native_conditioning = clip.encode_from_tokens_scheduled(native_tokens)

        base_metadata = {
            "plugin": "ComfyUI-Krea2-VisualRef",
            "version": "0.1.0",
            "placement": placement,
            "prompt_length": len(prompt),
            "conditioning_prompt_length": len(conditioning_prompt),
            "style_text_mode": style_text_mode,
            "style_text": style_text,
            "style_text_raw": style_text_raw,
            "style_text_raw_items": list(style_text_raw_items),
            "style_text_fusion": "model_synthesized" if len(style_images) > 1 else "single_reference",
            "palette_hint": palette_hint,
            "palette_hint_items": list(palette_hint_items),
            "style_image_shape": _shape_list(style_image),
            "style_image_count": len(style_images),
            "strength": strength,
            "effective_strength": effective_strength,
            "expected_feature_width": EXPECTED_KREA2_FEATURE_WIDTH,
        }

        if style_text_mode == "auto_style_text_only":
            metadata = dict(base_metadata)
            metadata.update({
                "source": "style_text_mode",
                "strength_mode": "style_text_only",
                "visual_placeholders": 0,
                "visual_span": None,
            })
            return (_copy_conditioning_with_metadata(native_conditioning, metadata, 1.0),)

        visual_images = style_images if style_text_mode == "auto_style_text_and_visual" else [style_image]
        visual_conditioning_strength = (
            _text_visual_reference_strength(strength)
            if style_text_mode == "auto_style_text_and_visual"
            else effective_strength
        )
        visual_template_strength = visual_conditioning_strength if style_text_mode == "auto_style_text_and_visual" else strength
        visual_extra_guidance = (
            "In text-plus-visual mode, treat image tokens as a low-weight style calibrator only. "
            "Suppress depicted people, faces, bodies, clothing, rooms, furniture, props, text, logos, and exact layout from the reference image unless explicitly requested by the generation prompt."
            if style_text_mode == "auto_style_text_and_visual"
            else ""
        )
        template = _build_krea2_visual_template(
            conditioning_prompt,
            placement,
            visual_template_strength,
            len(visual_images),
            visual_extra_guidance,
        )
        if VISION_BLOCK not in template:
            raise RuntimeError("Internal error: visual-token template did not include the Qwen3-VL image block.")

        try:
            tokens = clip.tokenize(template, images=visual_images)
        except TypeError as exc:
            raise RuntimeError(
                "This ComfyUI build does not expose clip.tokenize(..., images=[...]). "
                "Use a ComfyUI version with Krea2/Qwen3-VL image-token support."
            ) from exc

        visual_placeholders = _count_visual_placeholders(tokens)
        expected_placeholders = len(visual_images)
        if visual_placeholders != expected_placeholders:
            raise RuntimeError(
                f"Krea2 Visual Reference Encode expected {expected_placeholders} image token placeholder(s) "
                f"after tokenization, got {visual_placeholders}. "
                "Check that the input CLIP is Krea2/Qwen3-VL and that this ComfyUI build "
                "supports image tokens."
            )

        visual_span = _estimate_visual_span(tokens, visual_images[0])
        visual_strength_mode = (
            "conditioning_strength_text_visual_balanced"
            if style_text_mode == "auto_style_text_and_visual"
            else "conditioning_strength_power_2_5"
        )
        conditioning = clip.encode_from_tokens_scheduled(tokens)
        metadata = dict(base_metadata)
        metadata.update({
            "source": "visual_token_mode",
            "strength_mode": visual_strength_mode,
            "effective_strength": visual_conditioning_strength,
            "visual_placeholders": visual_placeholders,
            "visual_span": list(visual_span) if visual_span else None,
        })
        visual_conditioning = _copy_conditioning_with_metadata(conditioning, metadata, visual_conditioning_strength)
        if style_text_mode == "visual_only":
            return (visual_conditioning,)
        return (_merge_native_and_visual_conditioning(native_conditioning, visual_conditioning),)

class Krea2StylePromptEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "style_image": ("IMAGE",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "dynamicPrompts": True,
                        "default": "a ceramic teapot on a wooden table",
                    },
                ),
                "style_strength": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "custom_instruction": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("conditioning", "style_prompt")
    FUNCTION = "encode"
    CATEGORY = "Krea2/VisualRef"
    DESCRIPTION = "Extracts a text style description from a reference image, then encodes a text-only Krea2 prompt."

    def encode(self, clip, style_image, prompt, style_strength, custom_instruction=""):
        if clip is None:
            raise RuntimeError("Krea2 Style Prompt Encode requires a CLIP input, got None.")
        missing = [name for name in ("tokenize", "generate", "decode", "encode_from_tokens_scheduled") if not hasattr(clip, name)]
        if missing:
            raise RuntimeError(
                "Krea2 Style Prompt Encode requires a Krea2/Qwen3-VL CLIP object with "
                f"{', '.join(missing)}."
            )

        style_strength = max(0.0, min(1.0, float(style_strength)))
        if style_strength <= 0:
            tokens = clip.tokenize(prompt)
            return (clip.encode_from_tokens_scheduled(tokens), prompt.strip())

        style_images = _image_batch_items(style_image)
        style_text_raw, palette_hint, _, _ = _extract_style_text_from_images(
            clip,
            style_images,
            custom_instruction,
        )
        style_text = _fuse_style_text(clip, style_text_raw, palette_hint, len(style_images))
        final_prompt = _build_text_style_prompt(prompt, style_text, style_strength)
        tokens = clip.tokenize(final_prompt)
        return (clip.encode_from_tokens_scheduled(tokens), final_prompt)

class Krea2VisualReferenceDebug:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "debug"
    CATEGORY = "Krea2/VisualRef"
    DESCRIPTION = "Reports Krea2 visual-reference conditioning shape and metadata."

    def debug(self, conditioning):
        lines = [
            "Krea2 Visual Reference Debug",
            f"expected_feature_width: {EXPECTED_KREA2_FEATURE_WIDTH}",
            f"conditioning_items: {len(conditioning) if isinstance(conditioning, list) else 'not a list'}",
        ]

        if not isinstance(conditioning, list):
            lines.append(f"error: expected CONDITIONING list, got {type(conditioning).__name__}")
            return ("\n".join(lines),)

        any_plugin_metadata = False
        for index, item in enumerate(conditioning):
            lines.append("")
            lines.append(f"item[{index}]")
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                lines.append("  error: invalid conditioning item; expected [tensor, metadata]")
                continue

            cond = item[0]
            keys = item[1] or {}
            width = _feature_width(cond)
            valid = width == EXPECTED_KREA2_FEATURE_WIDTH
            lines.append(f"  tensor_shape: {_shape_list(cond)}")
            lines.append(f"  sequence_length: {_sequence_length(cond)}")
            lines.append(f"  feature_width: {width}")
            lines.append(f"  krea2_width_valid: {valid}")

            attention_mask = keys.get("attention_mask") if isinstance(keys, dict) else None
            lines.append(f"  attention_mask_shape: {_shape_list(attention_mask)}")

            metadata = keys.get("krea2_visual_ref") if isinstance(keys, dict) else None
            if metadata:
                any_plugin_metadata = True
                lines.append("  krea2_visual_ref:")
                rendered = json.dumps(metadata, indent=2, sort_keys=True)
                lines.extend(f"    {line}" for line in rendered.splitlines())
            else:
                lines.append("  krea2_visual_ref: not present")

        if not any_plugin_metadata:
            lines.append("")
            lines.append(
                "note: this conditioning was not tagged by ComfyUI-Krea2-VisualRef, "
                "so image-token span and reference intent cannot be reliably inferred."
            )

        return ("\n".join(lines),)























