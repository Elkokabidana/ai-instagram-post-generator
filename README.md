# AI Instagram Post Generator

A generative-AI pipeline that creates ready-to-publish Instagram posts:
Stable Diffusion generates the background image, then Persian text is
automatically overlaid with correct right-to-left shaping.

## What it does
- Generates a custom background image from a text prompt using Stable
  Diffusion (`diffusers`).
- Downloads and caches the Vazirmatn font (a popular open-source Persian
  typeface) on first run.
- Correctly reshapes and renders right-to-left Persian text on top of the
  image, centered automatically.
- Outputs a single publish-ready PNG.

## Tech stack
Python, PyTorch, Hugging Face Diffusers, Pillow, arabic-reshaper, python-bidi

## Usage
```bash
pip install -r requirements.txt

python generate_post.py \
  --prompt "minimal light-blue background, motivational style, instagram-ready" \
  --text "هر روز یه فرصت جدیده" \
  --output final_post.png
```

Runs on GPU automatically if available (`--device cuda`), otherwise falls
back to CPU (`--device cpu`, slower).

## Note on naming
This started as an experiment in automated content generation rather than
a multi-step decision-making agent — it's a straightforward
generate-then-compose pipeline, not an autonomous agent framework. Naming
it accordingly here for clarity.
