import torch.nn as nn
import torch
import torch.nn.functional as F

class SCBAM(nn.Module):
    def __init__(self, channels=32, groups=8, reduction=8, kernel_size=7):
        super().__init__()

        if channels % groups != 0:
            raise ValueError("channels must be divisible by groups")

        hidden_channels = max(1, channels // reduction)

        self.channels = channels
        self.groups = groups

        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, kernel_size=1)
        )

        self.shuffle_conv = nn.Conv1d(
            1, 1, kernel_size=3, padding=1, bias=False
        )
        self.shuffle_bn = nn.BatchNorm1d(1)

        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2
        )

    def channel_attention(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)

        attention = torch.sigmoid(
            self.channel_mlp(avg_pool) + self.channel_mlp(max_pool)
        )

        return x * attention

    def channel_shuffle(self, x):
        batch_size, channels, height, width = x.shape

        x = x.reshape(
            batch_size,
            self.groups,
            channels // self.groups,
            height,
            width
        )

        x = x.transpose(1, 2).contiguous()

        return x.reshape(batch_size, channels, height, width)

    def shuffle_block(self, x):
        batch_size, channels, height, width = x.shape

        x = self.channel_shuffle(x)

        x = x.permute(0, 2, 3, 1).contiguous()
        x = x.reshape(batch_size * height * width, 1, channels)

        x = self.shuffle_conv(x)
        x = self.shuffle_bn(x)
        x = F.relu(x, inplace=True)

        x = x.reshape(batch_size, height, width, channels)
        x = x.permute(0, 3, 1, 2).contiguous()

        return x

    def spatial_attention(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]

        attention = torch.sigmoid(
            self.spatial_conv(torch.cat([avg_pool, max_pool], dim=1))
        )

        return x * attention

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.shuffle_block(x)
        x = self.spatial_attention(x)

        return x