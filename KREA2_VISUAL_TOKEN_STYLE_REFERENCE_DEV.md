# Krea2 Visual Token Style Reference Plugin - Development Brief

Date: 2026-06-29

This document summarizes the research discussion and turns it into a development handoff for a new ComfyUI plugin project.

## Goal

Build a ComfyUI plugin that adds an experimental **Visual Token Mode** style reference workflow for Krea2.

The key idea is not to reverse-engineer a reference image into text. Instead, use the fact that Krea2 conditions on `Qwen3-VL-4B-Instruct` hidden states and try to pass the style reference image through Qwen3-VL's native visual-token path.

Target conditioning path:

```text
style image + prompt
  -> Qwen3-VL-4B visual/text tokens
  -> 12 selected hidden-state layers
  -> Krea2 conditioning tensor
  -> Krea2 DiT generation
```

## Why This Is Worth Building

Krea2's open weights do not appear to include the product-side official style-reference system. A common workaround is image captioning or prompt reverse engineering, but that is not novel and can already be handled by many tools.

The more interesting path is that Krea2's text encoder is not a traditional CLIP encoder. It is a Qwen3-VL-based conditioner, and Qwen3-VL has native visual understanding. If ComfyUI's Qwen3-VL tokenizer/model path can emit valid Krea2 conditioning while receiving image tokens, then a reference image may influence generation without converting the image to descriptive prompt text first.

This is experimental. Krea2 may not have been trained to interpret an image token as "style reference", so this may produce one of three outcomes:

- Useful style transfer: color, material, lighting, composition mood, or texture are influenced.
- Partial leakage: reference subject or layout contaminates the output.
- Noisy conditioning: image tokens hurt prompt following or generate unstable results.

The plugin should be built as an experiment-first tool with debugging visibility.

## Verified Facts

### Krea2 Model Identity

Krea2 is Krea's own image foundation model, not the same thing as FLUX.1 Krea.

Useful sources:

- Krea2 official page: <https://www.krea.ai/krea-2>
- Krea2 technical report: <https://www.krea.ai/blog/krea-2-technical-report>
- Official code: <https://github.com/krea-ai/krea-2>
- Krea-2 Raw: <https://huggingface.co/krea/Krea-2-Raw>
- Krea-2 Turbo: <https://huggingface.co/krea/Krea-2-Turbo>

### Raw vs Turbo

The official guidance is effectively:

```text
TRAIN on Raw, RUN on Turbo
```

- `Krea-2-Raw`: foundation/raw checkpoint, better target for LoRA/post-training.
- `Krea-2-Turbo`: distilled/post-trained fast inference checkpoint.

### VAE Finding

Earlier confusion: this was initially suspected to be about multiple VAE support.

Current understanding:

- Official Krea2 inference code defaults to the Qwen Image VAE via `QwenAutoencoder`.
- ComfyUI maps Krea2 to the `Wan21` latent format, same broad latent format family as Qwen Image in ComfyUI.
- This may allow some Wan2.1/Qwen Image compatible VAE behavior, but the plugin idea should not focus on VAE.

Official code reference:

- `autoencoder.py` in <https://github.com/krea-ai/krea-2>

ComfyUI reference:

- `comfy/supported_models.py`
- `comfy/latent_formats.py`

## Text Encoder / "CLIP" Finding

The important part is Krea2's conditioning encoder.

Official Krea2 code uses:

```python
TextEncoderConfig(model_id="Qwen/Qwen3-VL-4B-Instruct")
```

Official code reference:

- <https://github.com/krea-ai/krea-2/blob/main/encoder.py>
- <https://github.com/krea-ai/krea-2/blob/main/inference.py>

Krea2 does not use a normal SDXL/SD3-style CLIP conditioning tensor. It uses a stack of hidden states from Qwen3-VL-4B.

Selected layers:

```text
2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35
```

Shape concept:

```text
(batch, sequence, 12 * 2560)
= (batch, sequence, 30720)
```

In ComfyUI, `krea2` is a `CLIPLoader` type because ComfyUI calls text encoders "CLIP" generically. But Krea2 expects the special Krea2 wrapper, not a normal CLIP.

ComfyUI source references:

- <https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/text_encoders/krea2.py>
- <https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/text_encoders/qwen3vl.py>
- <https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/sd.py>
- <https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/ldm/krea2/model.py>

ComfyUI Krea2 model checks that the conditioning feature width matches:

```text
12 * 2560 = 30720
```

If not, it tells the user to load the text encoder with `CLIPLoader type 'krea2'`.

## Core Development Hypothesis

Because Krea2's conditioner is Qwen3-VL-4B and Qwen3-VL supports image tokens, a plugin may be able to construct Krea2-compatible conditioning that includes reference image visual tokens.

The intended mechanism:

```text
Krea2 prompt template
  + Qwen3-VL image token sequence
  + user prompt
  -> Qwen3-VL hidden states from Krea2-selected layers
  -> Krea2 valid conditioning tensor
```

This would be meaningfully different from image captioning because the reference image enters the hidden-state sequence directly.

## Important Template Concern

Do not blindly use a generic Qwen3-VL image chat template without checking how Krea2 crops template tokens.

Krea2 official encoder uses a special prompt prefix/suffix:

```text
<|im_start|>system
Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:
<|im_end|>
<|im_start|>user
{prompt}
<|im_end|>
<|im_start|>assistant
```

For visual-token mode, the likely template should insert the image token inside the user message:

```text
<|im_start|>system
Describe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:
<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>
{prompt}
<|im_end|>
<|im_start|>assistant
```

The implementation must verify that the output conditioning still contains the image token hidden states after Krea2's prefix-stripping logic.

## Proposed Plugin Name

Working names:

- `ComfyUI-Krea2-VisualRef`
- `ComfyUI-Krea2-VisualTokens`
- `ComfyUI-Krea2-StyleTokens`

Recommended: `ComfyUI-Krea2-VisualRef`

## First-Version Scope

Do not build a captioning fallback in v1. The whole point is Visual Token Mode.

Build only:

1. A node that creates Krea2-compatible conditioning from prompt + style image.
2. A debug node that proves image tokens are present.
3. Optional strength controls if feasible.

Avoid promising official style reference behavior.

## Proposed Nodes

### 1. `Krea2 Visual Reference Encode`

Inputs:

- `clip`: `CLIP`
- `prompt`: `STRING`
- `style_image`: `IMAGE`
- `strength`: `FLOAT`, default `1.0`, range `0.0-2.0`
- `placement`: enum, default `before_prompt`
  - `before_prompt`
  - `after_prompt`
- `reference_intent`: enum, default `style_only`
  - `style_only`
  - `style_and_composition`
  - `composition_only`

Output:

- `CONDITIONING`

Behavior:

- Requires the input `clip` to be Krea2's Qwen3-VL-4B text encoder.
- Tokenizes prompt with a Krea2-compatible image template.
- Passes `style_image` through Qwen3-VL visual-token handling.
- Returns conditioning shaped for Krea2.

### 2. `Krea2 Visual Reference Debug`

Inputs:

- `conditioning`: `CONDITIONING`

Outputs:

- `info`: `STRING`

Report:

- sequence length
- feature width
- expected Krea2 feature width: `30720`
- whether conditioning appears valid for Krea2
- estimated image-token count, if detectable
- estimated text-token count, if detectable

### 3. Optional: `Krea2 Visual Reference Strength`

Inputs:

- `text_only_conditioning`: `CONDITIONING`
- `visual_conditioning`: `CONDITIONING`
- `strength`: `FLOAT`

Output:

- `CONDITIONING`

Possible implementation:

- Encode text-only prompt.
- Encode image+text prompt.
- Identify additional visual token span.
- Scale visual token embeddings or blend visual token segment.

This may be difficult because sequence lengths differ. Start simple: provide strength only after basic visual-token conditioning works.

## Implementation Notes

### Find Existing ComfyUI APIs

Start from these files:

```text
comfy/text_encoders/krea2.py
comfy/text_encoders/qwen3vl.py
comfy/sd.py
comfy/ldm/krea2/model.py
nodes.py
```

Relevant classes/functions:

```text
Krea2Tokenizer
Krea2TEModel
Krea2Qwen3VLClipModel
Qwen3VLTokenizer
Qwen3VLClipModel
CLIPLoader type "krea2"
```

### Expected Conditioning Format

Krea2 conditioning must end up as:

```text
(B, seq, 30720)
```

Because:

```text
12 layers * 2560 hidden size = 30720
```

### Likely Implementation Strategy

Option A: subclass or wrap ComfyUI's existing Krea2 tokenizer/model path.

Recommended first attempt:

1. Reuse the user's existing Krea2 `CLIP` object loaded by ComfyUI.
2. Create custom tokenization that passes `images=[style_image]` into the Qwen3-VL tokenizer path.
3. Preserve Krea2's 12-layer hidden-state extraction.
4. Return normal ComfyUI `CONDITIONING`.

Option B: duplicate Krea2TEModel logic into the plugin and add image support.

This is more brittle but may be easier if ComfyUI's public APIs do not expose enough hooks.

### Strength Control Ideas

Start with no strength, or simple prompt-level strength wording:

```text
Use the reference image only for visual style: color palette, lighting, texture, rendering medium, composition mood. Do not copy subject identity.
```

Then test embedding-level strength:

- `strength=0`: use text-only conditioning.
- `strength=1`: use full visual-token conditioning.
- `strength>1`: scale visual token hidden states if token span can be isolated.

Do not spend too much time on strength before proving visual tokens affect output.

## Major Risks

### Risk 1: Krea2 Was Not Trained for Image-Conditioned Style Reference

Even if Qwen3-VL emits valid image-token hidden states, the Krea2 DiT may not know how to use them as style reference.

Mitigation:

- Present the node as experimental.
- Add debug tools.
- Test a wide range of images and prompts.

### Risk 2: Subject Leakage

The model may copy objects or composition from the reference image rather than just style.

Mitigation:

- Add `reference_intent` prompt templates.
- Test `style_only` instruction wording.
- Try placing image before vs after prompt.

### Risk 3: Prefix Stripping Removes Image Tokens

Krea2's existing encoder strips part of the prompt template. If the image token lands in the stripped region, the reference image will have no effect.

Mitigation:

- Debug token positions.
- Compare sequence length between text-only and image+text conditioning.
- Confirm output includes extra visual-token span.

### Risk 4: ComfyUI Internal API Drift

ComfyUI text encoder internals are not stable public plugin APIs.

Mitigation:

- Keep the plugin small.
- Pin compatibility to a tested ComfyUI commit/date.
- Fail with clear messages when expected methods are missing.

## Validation Plan

Use fixed prompt, seed, sampler, steps, CFG, resolution, and Krea2 checkpoint. Only change reference image or visual-token settings.

### Test 1: Image Token Presence

Compare:

```text
text-only conditioning sequence length
image+text conditioning sequence length
```

Expected:

```text
image+text sequence length > text-only sequence length
feature width == 30720
```

### Test 2: Null Image Control

Run:

- no reference image
- flat gray image
- strong style image

Expected:

- flat gray should have minimal style effect
- strong style image should produce measurable visual changes if method works

### Test 3: Style Without Subject Leakage

Prompt:

```text
a ceramic teapot on a wooden table
```

Reference images:

- neon cyberpunk street
- watercolor landscape
- vintage fashion photograph

Check:

- Does teapot remain?
- Does style change?
- Does reference subject leak?

### Test 4: Placement

Compare:

- image before prompt
- image after prompt

Check:

- prompt following
- style strength
- leakage

### Test 5: Reference Intent

Compare:

- style_only
- style_and_composition
- composition_only

Check whether instruction text affects what the model borrows.

## Recommended README Claim

Use cautious wording:

```text
Experimental visual-token reference conditioning for Krea2 in ComfyUI.

This plugin does not implement Krea's official product-side style reference system.
It uses Krea2's Qwen3-VL-4B conditioning path to test whether reference images can influence Krea2 generations through visual tokens.
```

Avoid claiming:

```text
Official Krea2 style reference
Full style transfer
Guaranteed reference fidelity
```

## Suggested Development Order

1. Create minimal ComfyUI custom node package.
2. Add node registration and basic UI inputs.
3. Inspect a loaded Krea2 `CLIP` object and identify callable encode/tokenize path.
4. Produce text-only Krea2 conditioning through plugin to match normal ComfyUI output.
5. Add image input to tokenization path.
6. Add debug output for sequence length and feature width.
7. Run fixed-seed comparisons.
8. Add placement and reference-intent controls.
9. Only after visible effect is confirmed, add strength controls.

## Open Questions For Developer

- Does ComfyUI's `CLIP` wrapper expose a clean path to pass `images=[]` through Krea2 tokenization?
- Does `Krea2TEModel.encode_token_weights` preserve image tokens or strip them accidentally?
- Does Qwen3-VL hidden-state output include image-token states in the same sequence in the current ComfyUI implementation?
- Does Krea2 DiT attend to visual-token positions in a useful way?
- Are different Qwen3-VL image resolutions/token counts stable in VRAM?

## Summary For New Session

Build a ComfyUI plugin that experiments with Krea2 style reference through Qwen3-VL visual tokens.

The plugin should not do image captioning. It should directly pass a reference image into Krea2's Qwen3-VL-4B conditioning path, preserve the 12 selected hidden layers, and output Krea2-valid conditioning.

The first milestone is not image quality. The first milestone is proving:

```text
style image changes Krea2 conditioning
conditioning remains feature width 30720
generation changes under fixed seed
```

If that works, then iterate on template wording, token placement, leakage reduction, and strength controls.
