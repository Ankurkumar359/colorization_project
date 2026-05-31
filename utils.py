import os
import torch
import torch.nn as nn
import torchvision.utils as vutils
import matplotlib.pyplot as plt


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def weights_init(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d)):
            if getattr(m, "weight", None) is not None:
                nn.init.normal_(m.weight.data, 1.0, 0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.constant_(m.bias.data, 0.0)


def denormalize(tensor):
    return tensor * 0.5 + 0.5


def save_sample_grid(gray, real, fake, output_path, nrow=4):
    ensure_dir(os.path.dirname(output_path))
    gray_rgb = gray.repeat(1, 3, 1, 1)
    grid = torch.cat([
        denormalize(gray_rgb),
        denormalize(real),
        denormalize(fake)
    ], dim=0)
    grid = vutils.make_grid(grid, nrow=nrow, padding=2)
    vutils.save_image(grid, output_path)


def batch_psnr(fake, real):
    fake = denormalize(fake)
    real = denormalize(real)
    mse = torch.mean((fake - real) ** 2, dim=[1, 2, 3])
    mse = torch.clamp(mse, min=1e-10)
    psnr = 10.0 * torch.log10(1.0 / mse)
    return psnr.mean().item()


def plot_metrics(history, save_dir):
    ensure_dir(save_dir)

    plt.figure(figsize=(10, 6))
    plt.plot(history["d_loss"], label="Discriminator Loss")
    plt.plot(history["g_loss"], label="Generator Loss")
    plt.plot(history["l1_loss"], label="L1 Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "losses.png"), bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    plt.plot(history["psnr"], label="PSNR")
    plt.xlabel("Epoch")
    plt.ylabel("PSNR")
    plt.title("Colorization Quality")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "psnr.png"), bbox_inches="tight")
    plt.close()


def save_checkpoint(model, path):
    ensure_dir(os.path.dirname(path))
    torch.save(model.state_dict(), path)


def load_checkpoint(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    return model