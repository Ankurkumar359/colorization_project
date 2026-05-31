import os
import argparse
import torch
from torch.utils.data import DataLoader

from dataset import LandscapeDataset
from models.generator import Generator
from utils import batch_psnr, ensure_dir, load_checkpoint, save_sample_grid


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a generator on holdout test data")
    parser.add_argument("--data_dir", default="data/landscapes", help="Path to dataset directory")
    parser.add_argument("--checkpoint", default="runs/colorization_run/checkpoints/generator_best.pth", help="Generator weights file")
    parser.add_argument("--output_dir", default="runs", help="Directory to save test outputs")
    parser.add_argument("--img_size", type=int, default=128, help="Image resize size")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for testing")
    parser.add_argument("--split_ratio", type=float, default=0.8, help="Train/test split ratio for holdout data")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for dataset split")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of data loader workers")
    return parser.parse_args()


def build_loader(data_dir, img_size, batch_size, split_ratio, seed, num_workers, device):
    dataset = LandscapeDataset(
        data_dir,
        img_size=img_size,
        split="test",
        split_ratio=split_ratio,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False,
    )


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    loader = build_loader(
        args.data_dir,
        args.img_size,
        args.batch_size,
        args.split_ratio,
        args.seed,
        args.num_workers,
        device,
    )

    gen = Generator().to(device)
    load_checkpoint(gen, args.checkpoint, device)
    gen.eval()

    results_dir = ensure_dir(os.path.join(args.output_dir, "colorization_run", "test_samples"))
    total_psnr = 0.0
    batch_count = 0

    with torch.no_grad():
        for batch_idx, (gray, real) in enumerate(loader, start=1):
            gray = gray.to(device)
            real = real.to(device)

            fake = gen(gray)
            batch_psnr_value = batch_psnr(fake.cpu(), real.cpu())

            save_sample_grid(
                gray.cpu(),
                real.cpu(),
                fake.cpu(),
                os.path.join(results_dir, f"holdout_batch_{batch_idx:03d}.png"),
            )

            total_psnr += batch_psnr_value
            batch_count += 1
            print(f"Batch {batch_idx}/{len(loader)} - PSNR: {batch_psnr_value:.2f}")

    if batch_count == 0:
        raise RuntimeError("No holdout images were found in the test split.")

    mean_psnr = total_psnr / batch_count
    print(f"Holdout test set PSNR: {mean_psnr:.2f}")
    print(f"Saved holdout outputs to: {results_dir}")


if __name__ == "__main__":
    main()
