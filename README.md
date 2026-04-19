# AI Meme Generator

Context-aware meme generator MVP built with Gradio, Transformers, BLIP image
captioning, optional Hugging Face text generation, and PIL meme rendering.

## Features

- Upload an image.
- Generate an image caption with BLIP.
- Generate top and bottom meme text from the image caption, topic, and style.
- Supports Classic, GenZ, Corporate, Dark Humor, and Wholesome styles.
- Overlay readable meme text with PIL.
- Export the generated meme as a PNG.
- Manual top/bottom text override for fast editing.

## Setup

Use Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```powershell
python app.py
```

Open the Gradio URL printed in the terminal, usually:

```text
http://127.0.0.1:7860
```

On this Codex desktop workspace, Python is available at:

```powershell
& 'C:\Users\dell\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' app.py
```

## LLM Options

The app tries text generation in this order:

1. Hugging Face Inference API when `HF_TOKEN` is set.
2. Local Transformers text-generation pipeline using `distilgpt2`.
3. A built-in context-aware meme template fallback.

For better hosted text generation:

```powershell
$env:HF_TOKEN="your_hugging_face_token"
$env:HF_TEXT_MODEL_ID="mistralai/Mistral-7B-Instruct-v0.2"
python app.py
```

For local model overrides:

```powershell
$env:BLIP_MODEL_ID="Salesforce/blip-image-captioning-base"
$env:LOCAL_TEXT_MODEL_ID="distilgpt2"
python app.py
```

## Notes

- First run downloads model weights, so it can take a few minutes.
- A GPU is optional. CPU works, but image captioning and local text generation
  are slower.
- If BLIP or the LLM is unavailable, the app still renders a meme using the
  provided context and templates.
