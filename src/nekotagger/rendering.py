"""Classify a single prominent rendering technique independently of tagger votes."""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from enum import StrEnum

from PIL import Image

from nekotagger.vision_review import ReviewError, VisionReviewer, review_jpeg


class StyleMode(StrEnum):
    SELECTIVE = "selective"
    PRIORITY = "priority"


class StyleProfile(StrEnum):
    AUTO = "auto"
    STANDARD = "standard"
    QWEN4 = "qwen4"

    def resolve(self, model: str) -> StyleProfile:
        if self != StyleProfile.AUTO:
            return self
        # Allow vendor prefixes and quantization suffixes, but not e.g. Qwen-4B.
        if re.search(r"(?<![a-z0-9])qwen[-_ ]?4(?![a-z0-9])", model, re.IGNORECASE):
            return StyleProfile.QWEN4
        return StyleProfile.STANDARD


STYLE_TAGS = ("graphite_(medium)", "draft", "lineart", "watercolor_effect", "anime_coloring")
STYLE_NAMES = frozenset((*STYLE_TAGS, "watercolor_(medium)", "sketch"))


@dataclass(frozen=True, slots=True)
class StyleObservation:
    style: str
    evidence: str


def style_prompt(mode: StyleMode, *, qwen4: bool = False) -> str:
    outlines = (
        "2. draft — compare the figure and the background separately. If the figure is shaded "
        "or colored but substantial scenery is mostly bare fine outlines on white, choose draft. "
        "Faint or colored outlines count. A blank background, highlights or a pale painted "
        "background do not count.\n"
        "3. lineart — both the figure and any scenery must be almost entirely unfilled outlines. "
        "A figure with clearly modeled hair, face or clothes rules out lineart, even with a "
        "very limited palette.\n"
        if qwen4 else
        "2. draft — substantial objects or scenery are still drawn in fine lines on white with "
        "little or no fill, contrasting with more finished parts. A blank background does not "
        "count.\n"
        "3. lineart — essentially the entire drawing consists of unfilled outlines, with almost "
        "no tonal modeling.\n"
    )
    criteria = (
        "5. anime_coloring — only for obvious CEL SHADING at thumbnail size. Broad, nearly flat "
        "areas of solid color are separated by simple, sharply cut shadow shapes on the main "
        "figure. Small highlights are fine. If soft blended modeling, diffuse shading and complex "
        "lighting are prominent, choose other even with some crisp shadow edges.\n"
        "6. other — ordinary digital anime illustration, smooth grayscale, mixed or unclear. "
        "Do not force a match."
        if mode == StyleMode.SELECTIVE else
        "5. anime_coloring — crisp cel shading on colored flat areas, with distinct cut-out "
        "shadow shapes. Highlights and slight gradients are fine. Anime character design alone "
        "is insufficient.\n"
        "6. other — ordinary softly modeled or glossy digital painting, smooth grayscale, "
        "another style or unclear."
    )
    return (
        "Choose ONE primary drawing-technique tag for a visual reference library. Judge "
        "appearance only, including digital imitations. Use the first clear match in this order. "
        "Consider both the background and the figure before deciding. The medium-like effects "
        "of the whole scene take priority over the character's shading.\n\n"
        "1. graphite_(medium) — neutral gray pencil strokes overlap to build tones and shadows. "
        "Exclude smooth grayscale fills.\n"
        f"{outlines}"
        "4. watercolor_effect — check the scenery independently. Does it resemble a luminous "
        "watercolor painting with layers of translucent color, pale gaps, broken edges and "
        "pigment bleeding softly together? Include a watercolor-like background behind a sharp, "
        "fully colored figure. A few isolated marks, smooth sunset lighting or background blur "
        "alone are insufficient.\n"
        f"{criteria}\n\n"
        "Give the selected style first, then one short Japanese sentence about the decisive "
        "visible marks. JSON only."
    )


def observe_style(
    reviewer: VisionReviewer, image: Image.Image, mode: StyleMode,
    *, profile: StyleProfile = StyleProfile.AUTO,
) -> StyleObservation:
    # Keep the full choice set even if some tags are disabled. Otherwise the model
    # can force a disabled style into a different category.
    choices = [*STYLE_TAGS, "other"]
    qwen4 = profile.resolve(reviewer.model) == StyleProfile.QWEN4
    jpeg = review_jpeg(image, long_edge=512 if qwen4 else 768)
    data = reviewer.request_object(
        "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
        style_prompt(mode, qwen4=qwen4),
        "rendering",
        {
            "type": "object",
            "properties": {
                "style": {"type": "string", "enum": choices},
                "evidence": {"type": "string"},
            },
            "required": ["style", "evidence"],
            "additionalProperties": False,
        },
        options={"seed": 42, "max_tokens": 512},
    )
    style, evidence = data.get("style"), data.get("evidence")
    if (
        set(data) != {"style", "evidence"} or not isinstance(style, str) or style not in choices
        or not isinstance(evidence, str) or not evidence.strip()
    ):
        raise ReviewError("描法の判定または根拠が正しくありません。")
    return StyleObservation(style, evidence.strip())
