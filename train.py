import os
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import LandscapeDataset
from models.discriminator import Discriminator
from models.generator import Generator
from utils import (
    batch_psnr,
    ensure_dir,
    plot_metrics,
    save_checkpoint,
    save_sample_grid,
    weights_init,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a colorization conditional GAN")
    parser.add_argument("--data_dir", default="data/landscapes", help="Path to training images")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Training batch size")
    parser.add_argument("--img_size", type=int, default=128, help="Size of training images")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--l1_lambda", type=float, default=100.0, help="L1 loss weight")
    parser.add_argument("--log_interval", type=int, default=50, help="Print interval in batches")
    parser.add_argument("--sample_interval", type=int, default=200, help="Save sample grids every this many steps")
    parser.add_argument("--output_dir", default="runs", help="Directory for checkpoints, samples, and plots")
    parser.add_argument("--max_hours", type=float, default=1.0, help="Maximum training time in hours")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker threads")
    return parser.parse_args()


def build_loader(data_dir, img_size, batch_size, num_workers, device):
    dataset = LandscapeDataset(data_dir, img_size=img_size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False,
        drop_last=True
    )


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    loader = build_loader(
        args.data_dir,
        args.img_size,
        args.batch_size,
        args.num_workers,
        device,
    )

    gen = Generator().to(device)
    disc = Discriminator().to(device)
    weights_init(gen)
    weights_init(disc)

    criterion_gan = nn.BCEWithLogitsLoss()
    criterion_l1 = nn.L1Loss()

    opt_g = torch.optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))

    run_dir = ensure_dir(os.path.join(args.output_dir, "colorization_run"))
    samples_dir = ensure_dir(os.path.join(run_dir, "samples"))
    plots_dir = ensure_dir(os.path.join(run_dir, "plots"))
    checkpoints_dir = ensure_dir(os.path.join(run_dir, "checkpoints"))

    history = {"d_loss": [], "g_loss": [], "l1_loss": [], "psnr": []}
    best_psnr = 0.0

    start_time = time.time()
    deadline = start_time + args.max_hours * 3600 - 60
    stop_training = False

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        d_epoch = 0.0
        g_epoch = 0.0
        l1_epoch = 0.0
        psnr_epoch = 0.0
        steps = 0

        for step, (gray, real) in enumerate(loader, start=1):
            gray = gray.to(device)
            real = real.to(device)

            fake = gen(gray)

            real_pred = disc(gray, real)
            fake_pred = disc(gray, fake.detach())
            real_loss = criterion_gan(real_pred, torch.ones_like(real_pred))
            fake_loss = criterion_gan(fake_pred, torch.zeros_like(fake_pred))
            d_loss = (real_loss + fake_loss) * 0.5

            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            fake_pred = disc(gray, fake)
            g_adv = criterion_gan(fake_pred, torch.ones_like(fake_pred))
            g_l1 = criterion_l1(fake, real) * args.l1_lambda
            g_loss = g_adv + g_l1

            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()

            batch_psnr_value = 0.0
            try:
                batch_psnr_value = batch_psnr(fake.detach().cpu(), real.detach().cpu())
            except Exception:
                batch_psnr_value = 0.0

            d_epoch += d_loss.item()
            g_epoch += g_loss.item()
            l1_epoch += g_l1.item()
            psnr_epoch += batch_psnr_value
            steps += 1

            if step % args.log_interval == 0:
                elapsed = time.time() - start_time
                print(
                    f"Epoch {epoch}/{args.epochs} | Step {step}/{len(loader)} | "
                    f"D: {d_loss.item():.4f} | G: {g_loss.item():.4f} | "
                    f"L1: {g_l1.item():.4f} | PSNR: {batch_psnr_value:.2f} | "
                    f"Elapsed: {elapsed / 60:.2f}m"
                )

            if step % args.sample_interval == 0 or step == len(loader):
                save_sample_grid(
                    gray[:4].cpu(),
                    real[:4].cpu(),
                    fake[:4].cpu(),
                    os.path.join(samples_dir, f"epoch{epoch:02d}_step{step:04d}.png"),
                )

            if time.time() > deadline:
                stop_training = True
                break

        if steps == 0:
            break

        epoch_d = d_epoch / steps
        epoch_g = g_epoch / steps
        epoch_l1 = l1_epoch / steps
        epoch_psnr = psnr_epoch / steps

        history["d_loss"].append(epoch_d)
        history["g_loss"].append(epoch_g)
        history["l1_loss"].append(epoch_l1)
        history["psnr"].append(epoch_psnr)

        print(
            f"Epoch {epoch} complete | D: {epoch_d:.4f} | G: {epoch_g:.4f} | "
            f"L1: {epoch_l1:.4f} | PSNR: {epoch_psnr:.2f}"
        )

        plot_metrics(history, plots_dir)

        epoch_checkpoint = os.path.join(checkpoints_dir, f"generator_epoch{epoch:02d}.pth")
        save_checkpoint(gen, epoch_checkpoint)

        if epoch_psnr > best_psnr:
            best_psnr = epoch_psnr
            save_checkpoint(gen, os.path.join(checkpoints_dir, "generator_best.pth"))

        if stop_training:
            print("Reached maximum training time limit. Stopping early.")
            break

    save_checkpoint(gen, os.path.join(run_dir, "generator_final.pth"))
    save_checkpoint(disc, os.path.join(run_dir, "discriminator_final.pth"))
    plot_metrics(history, plots_dir)
    print(f"Training finished. Results saved to: {run_dir}")


if __name__ == "__main__":
    main()