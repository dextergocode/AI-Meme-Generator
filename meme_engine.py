from __future__ import annotations

import json
import os
import random
import re
import textwrap
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont


BLIP_MODEL_ID = os.getenv("BLIP_MODEL_ID", "Salesforce/blip-image-captioning-base")
LOCAL_TEXT_MODEL_ID = os.getenv("LOCAL_TEXT_MODEL_ID", "distilgpt2")
HF_TEXT_MODEL_ID = os.getenv("HF_TEXT_MODEL_ID", "mistralai/Mistral-7B-Instruct-v0.2")
HF_TOKEN = os.getenv("HF_TOKEN", "")

MAX_IMAGE_SIDE = 1280
OUTLINE_RATIO = 0.075


class CaptioningError(RuntimeError):
    pass


class GenerationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MemeText:
    top: str
    bottom: str


STYLE_BRIEFS = {
    "Classic": "classic internet meme, punchy, broad, instantly readable",
    "GenZ": "GenZ tone, chaotic, slangy, short, social media native",
    "Corporate": "office humor, startup culture, meetings, dashboards, KPIs",
    "Dark Humor": "dry and mildly dark, but not hateful, graphic, or targeted",
    "Wholesome": "warm, playful, supportive, cozy internet humor",
}


TEMPLATES = {
    "Classic": [
        ("WHEN {topic} LOOKS EASY", "BUT {caption} HAS OTHER PLANS"),
        ("ME: I GOT THIS", "{caption} ENTERS THE CHAT"),
        ("NOBODY:", "ME EXPLAINING {topic} TO {caption}"),
        ("THAT MOMENT WHEN", "{caption} BECOMES A {topic} PROBLEM"),
    ],
    "GenZ": [
        ("POV: YOU SAID {topic} IS EASY", "{caption} SAID BET"),
        ("BESTIE I WAS NOT READY", "FOR {caption} IN MY {topic} ERA"),
        ("ME TRYING TO BE NORMAL", "{caption} IS GIVING {topic} ARC"),
        ("NO THOUGHTS JUST VIBES", "AND SOMEHOW {topic} BECAME {caption}"),
    ],
    "Corporate": [
        ("LET'S CIRCLE BACK ON {topic}", "{caption} HAS BLOCKERS"),
        ("Q4 ROADMAP:", "{caption} BUT MAKE IT SCALABLE"),
        ("MEETING COULD HAVE BEEN AN EMAIL", "{caption} STILL NEEDS ALIGNMENT"),
        ("STAKEHOLDERS ASKED FOR {topic}", "WE DELIVERED {caption} SYNERGY"),
    ],
    "Dark Humor": [
        ("ME TRUSTING {topic}", "{caption} PREPARES THE CONSEQUENCES"),
        ("EVERYTHING IS FINE", "{caption} WOULD LIKE TO DISAGREE"),
        ("OPTIMISM ENTERED THE ROOM", "{caption} ESCORTED IT OUT"),
        ("MY COPING STRATEGY FOR {topic}", "STARING AT {caption}"),
    ],
    "Wholesome": [
        ("SMALL WIN OF THE DAY", "{caption} MADE {topic} BETTER"),
        ("WHEN {topic} GETS STRESSFUL", "{caption} BRINGS THE GOOD VIBES"),
        ("GENTLE REMINDER:", "EVEN {caption} IS DOING ITS BEST"),
        ("ME SHOWING UP FOR {topic}", "{caption} SHOWING UP FOR ME"),
    ],
}


def generate_image_caption(image: Image.Image) -> str:
    """Caption an uploaded image with BLIP through Transformers."""
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except Exception as exc:  # pragma: no cover - depends on local install
        raise CaptioningError(
            "install transformers and torch to enable BLIP captioning"
        ) from exc

    try:
        processor, model, device = _load_blip(
            BlipProcessor,
            BlipForConditionalGeneration,
            torch,
        )
    except Exception as exc:  # pragma: no cover - model download/runtime dependent
        raise CaptioningError(str(exc)) from exc
    rgb_image = _fit_image(image.convert("RGB"), MAX_IMAGE_SIDE)
    inputs = processor(rgb_image, return_tensors="pt").to(device)

    try:
        output = model.generate(**inputs, max_new_tokens=40)
        caption = processor.decode(output[0], skip_special_tokens=True)
    except Exception as exc:  # pragma: no cover - model runtime dependent
        raise CaptioningError(str(exc)) from exc

    caption = clean_text(caption)
    if not caption:
        raise CaptioningError("BLIP returned an empty caption")
    return caption


@lru_cache(maxsize=1)
def _load_blip(processor_cls, model_cls, torch_module):
    device = "cuda" if torch_module.cuda.is_available() else "cpu"
    processor = processor_cls.from_pretrained(BLIP_MODEL_ID)
    model = model_cls.from_pretrained(BLIP_MODEL_ID)
    model.to(device)
    model.eval()
    return processor, model, device


def generate_meme_text(
    image_caption: str,
    topic: str,
    style: str,
    extra_context: str = "",
    force_template: bool = False,
) -> tuple[str, str]:
    style = style if style in STYLE_BRIEFS else "Classic"
    topic = clean_text(topic) or "life"
    image_caption = clean_text(image_caption) or "this image"
    extra_context = clean_text(extra_context)

    if force_template:
        return template_meme_text(image_caption, topic, style)

    if HF_TOKEN:
        try:
            return generate_with_hf_api(image_caption, topic, style, extra_context)
        except GenerationError:
            raise
        except Exception as exc:  # pragma: no cover - network dependent
            raise GenerationError(str(exc)) from exc

    try:
        return generate_with_local_pipeline(image_caption, topic, style, extra_context)
    except GenerationError:
        raise
    except Exception as exc:  # pragma: no cover - model runtime dependent
        raise GenerationError(str(exc)) from exc


def generate_with_hf_api(
    image_caption: str,
    topic: str,
    style: str,
    extra_context: str,
) -> tuple[str, str]:
    prompt = build_llm_prompt(image_caption, topic, style, extra_context)
    url = f"https://api-inference.huggingface.co/models/{HF_TEXT_MODEL_ID}"
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 80,
            "temperature": 0.85,
            "return_full_text": False,
        },
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="ignore")
        raise GenerationError(f"Hugging Face API error {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise GenerationError(f"Hugging Face API unavailable: {exc.reason}") from exc

    try:
        data = json.loads(body)
    except json.JSONDecodeError as exc:
        raise GenerationError("Hugging Face API returned invalid JSON") from exc

    if isinstance(data, dict) and data.get("error"):
        raise GenerationError(str(data["error"]))

    text = ""
    if isinstance(data, list) and data:
        text = data[0].get("generated_text", "")
    elif isinstance(data, dict):
        text = data.get("generated_text", "")

    return parse_or_template(text, image_caption, topic, style)


def generate_with_local_pipeline(
    image_caption: str,
    topic: str,
    style: str,
    extra_context: str,
) -> tuple[str, str]:
    try:
        from transformers import pipeline
    except Exception as exc:
        raise GenerationError(
            "set HF_TOKEN for the Hugging Face Inference API or install transformers"
        ) from exc

    generator = _load_text_generator(pipeline)
    prompt = build_llm_prompt(image_caption, topic, style, extra_context)
    output = generator(
        prompt,
        max_new_tokens=70,
        num_return_sequences=1,
        temperature=0.9,
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id,
    )
    text = output[0].get("generated_text", "")
    text = text.replace(prompt, "", 1).strip()
    return parse_or_template(text, image_caption, topic, style)


@lru_cache(maxsize=1)
def _load_text_generator(pipeline_fn):
    return pipeline_fn("text-generation", model=LOCAL_TEXT_MODEL_ID)


def build_llm_prompt(
    image_caption: str,
    topic: str,
    style: str,
    extra_context: str,
) -> str:
    context_line = f"\nExtra context: {extra_context}" if extra_context else ""
    return textwrap.dedent(
        f"""
        Create one funny meme for a social media post.
        Image: {image_caption}
        Topic: {topic}
        Style: {STYLE_BRIEFS[style]}{context_line}

        Return exactly two short lines in this format:
        TOP: ...
        BOTTOM: ...
        """
    ).strip()


def parse_or_template(
    text: str,
    image_caption: str,
    topic: str,
    style: str,
) -> tuple[str, str]:
    top = ""
    bottom = ""
    for raw_line in text.splitlines():
        line = raw_line.strip().strip('"')
        if line.upper().startswith("TOP:"):
            top = line.split(":", 1)[1].strip()
        elif line.upper().startswith("BOTTOM:"):
            bottom = line.split(":", 1)[1].strip()

    if not top or not bottom:
        lines = [
            clean_text(line)
            for line in re.split(r"[\n|]+", text)
            if clean_text(line)
        ]
        if len(lines) >= 2:
            top, bottom = lines[0], lines[1]

    top = normalize_meme_line(top)
    bottom = normalize_meme_line(bottom)
    if not top or not bottom:
        return template_meme_text(image_caption, topic, style)

    return top, bottom


def template_meme_text(image_caption: str, topic: str, style: str) -> tuple[str, str]:
    caption = compact_caption(image_caption)
    template = random.choice(TEMPLATES.get(style, TEMPLATES["Classic"]))
    return (
        normalize_meme_line(template[0].format(topic=topic, caption=caption)),
        normalize_meme_line(template[1].format(topic=topic, caption=caption)),
    )


def render_meme(
    image: Image.Image,
    top_text: str,
    bottom_text: str,
    output_width: int = 1080,
) -> Image.Image:
    image = image.convert("RGB")
    image = _fit_image(image, output_width)
    draw_image = image.copy()
    draw = ImageDraw.Draw(draw_image)
    width, height = draw_image.size
    margin = max(18, int(width * 0.045))
    max_text_width = width - 2 * margin
    max_block_height = int(height * 0.28)

    top_lines, top_font = fit_text_block(
        draw,
        top_text,
        max_text_width=max_text_width,
        max_block_height=max_block_height,
        start_size=max(34, int(width * 0.105)),
    )
    bottom_lines, bottom_font = fit_text_block(
        draw,
        bottom_text,
        max_text_width=max_text_width,
        max_block_height=max_block_height,
        start_size=max(34, int(width * 0.105)),
    )

    draw_text_block(
        draw,
        top_lines,
        top_font,
        y=margin,
        image_width=width,
        stroke_width=max(2, int(top_font.size * OUTLINE_RATIO)),
    )
    bottom_height = block_height(draw, bottom_lines, bottom_font)
    draw_text_block(
        draw,
        bottom_lines,
        bottom_font,
        y=height - margin - bottom_height,
        image_width=width,
        stroke_width=max(2, int(bottom_font.size * OUTLINE_RATIO)),
    )
    return draw_image


def fit_text_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_text_width: int,
    max_block_height: int,
    start_size: int,
) -> tuple[list[str], ImageFont.FreeTypeFont]:
    text = normalize_meme_line(text)
    for size in range(start_size, 18, -2):
        font = load_font(size)
        lines = wrap_text_by_pixels(draw, text, font, max_text_width)
        if not lines:
            continue
        widest = max(text_width(draw, line, font) for line in lines)
        if widest <= max_text_width and block_height(draw, lines, font) <= max_block_height:
            return lines, font

    font = load_font(18)
    return wrap_text_by_pixels(draw, text, font, max_text_width), font


def draw_text_block(
    draw: ImageDraw.ImageDraw,
    lines: Iterable[str],
    font: ImageFont.FreeTypeFont,
    y: int,
    image_width: int,
    stroke_width: int,
) -> None:
    line_spacing = max(4, int(font.size * 0.12))
    current_y = y
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font, stroke_width=stroke_width)
        line_width = bbox[2] - bbox[0]
        x = (image_width - line_width) // 2
        draw.text(
            (x, current_y),
            line,
            font=font,
            fill="white",
            stroke_width=stroke_width,
            stroke_fill="black",
        )
        current_y += (bbox[3] - bbox[1]) + line_spacing


def wrap_text_by_pixels(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if text_width(draw, trial, font) <= max_width:
            current = trial
            continue
        if current:
            lines.append(current)
        if text_width(draw, word, font) <= max_width:
            current = word
        else:
            chunks = split_long_word(draw, word, font, max_width)
            lines.extend(chunks[:-1])
            current = chunks[-1]
    if current:
        lines.append(current)
    return lines


def split_long_word(
    draw: ImageDraw.ImageDraw,
    word: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    chunks: list[str] = []
    current = ""
    for char in word:
        trial = current + char
        if current and text_width(draw, trial, font) > max_width:
            chunks.append(current)
            current = char
        else:
            current = trial
    if current:
        chunks.append(current)
    return chunks or [word]


def block_height(
    draw: ImageDraw.ImageDraw,
    lines: Iterable[str],
    font: ImageFont.FreeTypeFont,
) -> int:
    line_list = list(lines)
    if not line_list:
        return 0
    line_spacing = max(4, int(font.size * 0.12))
    heights = []
    for line in line_list:
        bbox = draw.textbbox((0, 0), line, font=font)
        heights.append(bbox[3] - bbox[1])
    return sum(heights) + line_spacing * (len(heights) - 1)


def text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0]


@lru_cache(maxsize=64)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    font_paths = [
        Path("C:/Windows/Fonts/impact.ttf"),
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/Arial.ttf"),
    ]
    for font_path in font_paths:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)

    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size=size)
    except OSError:
        return ImageFont.load_default(size=size)


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_meme_line(value: str) -> str:
    value = clean_text(value)
    value = re.sub(r"^(TOP|BOTTOM)\s*:\s*", "", value, flags=re.IGNORECASE)
    value = value.strip(" \"'")
    value = value[:95].rstrip()
    return value.upper()


def compact_caption(value: str) -> str:
    value = clean_text(value)
    value = re.sub(r"^(a|an|the)\s+", "", value, flags=re.IGNORECASE)
    words = value.split()
    if len(words) > 7:
        value = " ".join(words[:7])
    return value.upper() or "THIS IMAGE"


def _fit_image(image: Image.Image, max_side: int) -> Image.Image:
    width, height = image.size
    if max(width, height) <= max_side:
        return image
    scale = max_side / max(width, height)
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)
