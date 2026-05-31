import os
import argparse
from PIL import Image

import torch
import torchvision.transforms as transforms
import torchvision.transforms.functional as F

from models.generator import Generator
from utils import ensure_dir, load_checkpoint


def denormalize(tensor):
    return tensor * 0.5 + 0.5


def parse_args():
    parser = argparse.ArgumentParser(description="Colorize a single grayscale image using a trained generator.")
    parser.add_argument("--input", default="test.jpg", help="Path to the input image")
    parser.add_argument("--output", default="colorized_output.png", help="Path to save the colorized output")
    parser.add_argument("--checkpoint", default="runs/colorization_run/checkpoints/generator_best.pth", help="Generator weights file")
    parser.add_argument("--img_size", type=int, default=256, help="Resize size for input image")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f"Input image not found: {args.input}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    gen = Generator().to(device)
    load_checkpoint(gen, args.checkpoint, device)
    gen.eval()

    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    img = Image.open(args.input).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)
    gray = F.rgb_to_grayscale(img_t, num_output_channels=1)

    with torch.no_grad():
        fake = gen(gray)[0].cpu()

    fake = denormalize(fake).clamp(0, 1)
    output_img = transforms.ToPILImage()(fake)

    output_path = args.output
    ensure_dir(os.path.dirname(output_path) or ".")
    output_img.save(output_path)
    print(f"Saved colorized image to: {output_path}")


if __name__ == "__main__":
    main()
