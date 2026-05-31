import torch
import torch.nn as nn


class Down(nn.Module):
    def __init__(self, in_channels, out_channels, normalize=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False)]

        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))

        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=False):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]

        if dropout:
            layers.append(nn.Dropout(0.5))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder (128 → 16)
        self.down1 = Down(1, 64, normalize=False)   # 128
        self.down2 = Down(64, 128)                  # 64
        self.down3 = Down(128, 256)                 # 32
        self.down4 = Down(256, 512)                 # 16

        # Decoder (8 → 128)
        self.up1 = Up(512, 256, dropout=True)       # 16
        self.up2 = Up(512, 128, dropout=True)       # 32
        self.up3 = Up(256, 64, dropout=True)        # 64
        self.up4 = Up(128, 64)                      # 128

        # Final output (NO upsampling here!)
        self.final = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        d1 = self.down1(x)   # 64x64
        d2 = self.down2(d1)  # 32x32
        d3 = self.down3(d2)  # 16x16
        d4 = self.down4(d3)  # 8x8

        u1 = self.up1(d4)                       # 16x16
        u2 = self.up2(torch.cat([u1, d3], 1))  # 32x32
        u3 = self.up3(torch.cat([u2, d2], 1))  # 64x64
        u4 = self.up4(torch.cat([u3, d1], 1))  # 128x128

        return self.final(u4)