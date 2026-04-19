import os
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image

from meme_engine import (
    CaptioningError,
    GenerationError,
    generate_image_caption,
    generate_meme_text,
    render_meme,
)


DEFAULT_TOPIC = "social media"
STYLE_OPTIONS = ["Classic", "GenZ", "Corporate", "Dark Humor", "Wholesome"]
APP_THEME = gr.themes.Soft()


def build_meme(
    image: Image.Image | None,
    topic: str,
    style: str,
    custom_context: str,
    top_override: str,
    bottom_override: str,
) -> tuple[Image.Image | None, str, str, str | None]:
    if image is None:
        raise gr.Error("Upload an image first.")

    topic = (topic or DEFAULT_TOPIC).strip()
    style = style or "Classic"
    custom_context = (custom_context or "").strip()

    status_lines: list[str] = []
    try:
        image_caption = generate_image_caption(image)
        status_lines.append("BLIP caption generated.")
    except CaptioningError as exc:
        image_caption = custom_context or "an uploaded image"
        status_lines.append(f"BLIP unavailable: {short_error(exc)}")

    if top_override.strip() or bottom_override.strip():
        top_text = top_override.strip()
        bottom_text = bottom_override.strip()
        status_lines.append("Using manual text overrides.")
    else:
        try:
            top_text, bottom_text = generate_meme_text(
                image_caption=image_caption,
                topic=topic,
                style=style,
                extra_context=custom_context,
            )
            status_lines.append("Meme text generated.")
        except GenerationError as exc:
            top_text, bottom_text = generate_meme_text(
                image_caption=image_caption,
                topic=topic,
                style=style,
                extra_context=custom_context,
                force_template=True,
            )
            status_lines.append(f"LLM unavailable: {short_error(exc)}")

    meme = render_meme(image, top_text=top_text, bottom_text=bottom_text)

    output_dir = Path(tempfile.gettempdir()) / "ai_meme_generator"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "meme.png"
    meme.save(output_path)

    status = "\n".join(status_lines)
    return meme, image_caption, status, str(output_path)


def short_error(exc: Exception, max_length: int = 180) -> str:
    message = str(exc).replace("\n", " ").strip()
    if not message:
        return exc.__class__.__name__
    first_sentence = message.split(". ")[0].strip()
    if len(first_sentence) <= max_length:
        return first_sentence
    return first_sentence[: max_length - 3].rstrip() + "..."


with gr.Blocks(title="AI Meme Generator") as demo:
    gr.Markdown("# AI Meme Generator")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="pil", label="Image")
            topic_input = gr.Textbox(
                label="Topic",
                value=DEFAULT_TOPIC,
                placeholder="startup life, exams, dating apps, cricket...",
            )
            style_input = gr.Dropdown(
                choices=STYLE_OPTIONS,
                value="Classic",
                label="Meme style",
            )
            custom_context_input = gr.Textbox(
                label="Extra context",
                placeholder="Optional context for better jokes",
                lines=2,
            )

            with gr.Accordion("Manual text override", open=False):
                top_override_input = gr.Textbox(label="Top text", lines=2)
                bottom_override_input = gr.Textbox(label="Bottom text", lines=2)

            generate_button = gr.Button("Generate Meme", variant="primary")

        with gr.Column(scale=1):
            meme_output = gr.Image(type="pil", label="Generated meme")
            caption_output = gr.Textbox(label="Image understanding", lines=2)
            status_output = gr.Textbox(label="Status", lines=3)
            file_output = gr.File(label="Exported PNG")

    generate_button.click(
        fn=build_meme,
        inputs=[
            image_input,
            topic_input,
            style_input,
            custom_context_input,
            top_override_input,
            bottom_override_input,
        ],
        outputs=[meme_output, caption_output, status_output, file_output],
    )


if __name__ == "__main__":
    demo.launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
        theme=APP_THEME,
    )
