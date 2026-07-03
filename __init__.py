"""Experimental Krea2 visual-token reference conditioning nodes for ComfyUI."""

try:
    from .nodes import Krea2StylePromptEncode, Krea2VisualReferenceDebug, Krea2VisualReferenceEncode
except ImportError:
    from nodes import Krea2StylePromptEncode, Krea2VisualReferenceDebug, Krea2VisualReferenceEncode

NODE_CLASS_MAPPINGS = {
    "Krea2VisualReferenceEncode": Krea2VisualReferenceEncode,
    "Krea2VisualReferenceDebug": Krea2VisualReferenceDebug,
    "Krea2StylePromptEncode": Krea2StylePromptEncode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2VisualReferenceEncode": "Krea2 Visual Reference Encode",
    "Krea2VisualReferenceDebug": "Krea2 Visual Reference Debug",
    "Krea2StylePromptEncode": "Krea2 Style Prompt Encode",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
