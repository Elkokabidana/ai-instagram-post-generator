"""
Generates Instagram-ready posts by combining Stable Diffusion image
generation with automatic Persian text overlay (supports RTL text shaping).

Usage:
    python generate_post.py --prompt "minimal blue background, motivational style" \
                             --text "هر روز یه فرصت جدیده" \
                             --output final_post.png
"""

import argparse
import os

import requests
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    RTL_SUPPORT = True
except ImportError:
    RTL_SUPPORT = False

FONT_URL = "https://github.com/rastikerdar/vazirmatn/raw/master/fonts/ttf/Vazirmatn-Regular.ttf"
FONT_PATH = "Vazirmatn-Regular.ttf"


def ensure_font(font_path: str = FONT_PATH) -> str:
    if not os.path.exists(font_path):
        response = requests.get(FONT_URL, timeout=15)
        response.raise_for_status()
        with open(font_path, "wb") as f:
            f.write(response.content)
    return font_path


def generate_image(prompt: str, size: int, steps: int, device: str) -> Image.Image:
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4", torch_dtype=dtype
    )
    pipe = pipe.to(device)
    image = pipe(prompt, height=size, width=size, num_inference_steps=steps).images[0]
    return image


def shape_persian_text(text: str) -> str:
    """Reshapes Persian/Arabic text for correct right-to-left rendering."""
    if not RTL_SUPPORT:
        return text  # falls back to unshaped text if libs aren't installed
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


def overlay_text(image: Image.Image, text: str, font_path: str, font_size: int, color: str) -> Image.Image:
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, font_size)

    display_text = shape_persian_text(text)
    bbox = draw.textbbox((0, 0), display_text, font=font)
    text_width, text_height = bbox[2] - bbox[0], bbox[3] - bbox[1]

    x = (image.width - text_width) // 2
    y = (image.height - text_height) // 2
    draw.text((x, y), display_text, font=font, fill=color)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True, help="Image generation prompt")
    parser.add_argument("--text", required=True, help="Persian caption to overlay")
    parser.add_argument("--output", default="final_post.png")
    parser.add_argument("--size", type=int, default=1080)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--font-size", type=int, default=80)
    parser.add_argument("--color", default="white")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    font_path = ensure_font()
    image = generate_image(args.prompt, args.size, args.steps, args.device)
    image = overlay_text(image, args.text, font_path, args.font_size, args.color)
    image.save(args.output)
    print(f"Saved post to {args.output}")


if __name__ == "__main__":
    main()
