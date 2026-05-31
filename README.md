# Image Colorization with Conditional GAN

This project implements a black-and-white image colorization model using a conditional Generative Adversarial Network (cGAN) based on a U-Net-style generator and patch-based discriminator.

## What we are doing

- Converting grayscale landscape images into realistic RGB color images.
- Training a conditional GAN where the generator predicts color images conditioned on grayscale input.
- Using an adversarial loss plus an L1 reconstruction loss to encourage both realism and fidelity.
- Saving sample outputs and metrics so training progress can be reviewed visually.

## Project flow

1. **Prepare the dataset**
   - Put color images in `data/landscapes/`.
   - The dataset loader converts color images to grayscale input and uses the original color image as the target.

2. **Build the model**
   - The generator is a U-Net-like architecture that learns to map grayscale inputs back to RGB.
   - The discriminator learns to distinguish between real color images and generator outputs, using the grayscale image as additional context.

3. **Train the model**
   - A training loop alternates between updating the discriminator and generator.
   - We use `BCEWithLogitsLoss` for adversarial training and `L1Loss` for reconstruction.
   - At regular intervals, the script saves sample image grids and plots of training metrics.
   - Training is limited to one hour by default, so it does not run indefinitely.

4. **Review results**
   - Sample images are saved to `runs/colorization_run/samples/`.
   - Loss and PSNR plots are saved to `runs/colorization_run/plots/`.
   - Model weights are stored in `runs/colorization_run/checkpoints/`.

## Files and directories

- `train.py` - main training script
- `dataset.py` - custom dataset loader for landscape images
- `utils.py` - helper functions for saving images, plotting metrics, and model checkpointing
- `models/generator.py` - generator network definition
- `models/discriminator.py` - discriminator network definition
- `test.py` - holdout split evaluation script
- `inference.py` - single-image colorization script
- `requirements.txt` - required Python packages
- `README.md` - project overview and instructions

## Setup

1. Create and activate the virtual environment:

```powershell
cd C:\Users\ankur\OneDrive\Documents\colorization_project
.venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## How to run

Start training with:

```powershell
python train.py --data_dir data/landscapes --epochs 20 --batch_size 8 --img_size 256 --output_dir runs --max_hours 1.0
```

Recommended options:

- `--data_dir`: dataset path
- `--epochs`: number of training epochs
- `--batch_size`: batch size during training
- `--img_size`: image resize size
- `--sample_interval`: save sample image grids every N steps
- `--max_hours`: maximum training time in hours

Run evaluation on the holdout test split:

```powershell
python test.py --data_dir data/landscapes --checkpoint runs/colorization_run/checkpoints/generator_best.pth --output_dir runs
```

Colorize a single image with inference:

```powershell
python inference.py --input test.jpg --checkpoint runs/colorization_run/checkpoints/generator_best.pth --output colorized_output.png
```

## Expected outputs

- `runs/colorization_run/samples/` - generated sample images during training
- `runs/colorization_run/plots/` - training loss and PSNR graphs
- `runs/colorization_run/checkpoints/` - saved model weights

## Notes

- The model may perform best with a GPU available, but it can also run on CPU.
- For the best outcome, use a reasonably sized landscape dataset and keep the training time within the one-hour limit.
- If the dataset is small, reduce `img_size` or `batch_size` to improve speed.

## Final report

### 1. Project summary

- Objective: colorize grayscale landscape images using a conditional GAN.
- Model: U-Net generator and patch-based discriminator.
- Training objective: adversarial loss + L1 reconstruction loss.

### 2. Dataset details

- Source directory: `data/landscapes/`
- Number of images: `____90001____`
- Image size used: `____128____`

### 3. Training setup

- Epochs: `____4____`
- Batch size: `____8____`
- Learning rate: `___0.0002_____`

### 4. Results

- PSNR: `____24.67____`
