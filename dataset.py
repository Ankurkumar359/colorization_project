import os
import random
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as F

class LandscapeDataset(Dataset):
    def __init__(self, root_dir, img_size=128, split=None, split_ratio=0.8, seed=42):
        self.root_dir = root_dir
        self.image_files = [
            f for f in os.listdir(root_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        if len(self.image_files) == 0:
            raise ValueError(f"No image files found in {root_dir}")

        if split is not None:
            if split not in ("train", "test"):
                raise ValueError("split must be 'train' or 'test'")

            rng = random.Random(seed)
            rng.shuffle(self.image_files)

            split_index = int(len(self.image_files) * split_ratio)
            if split == "train":
                self.image_files = self.image_files[:split_index]
            else:
                self.image_files = self.image_files[split_index:]

            if len(self.image_files) == 0:
                raise ValueError(
                    f"No images available for split='{split}' with split_ratio={split_ratio}"
                )

        if split == "train":
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        path = os.path.join(self.root_dir, self.image_files[idx])
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        gray = F.rgb_to_grayscale(img, num_output_channels=1)
        return gray, img