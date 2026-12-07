"""ResNet for time series classification (Wang, Yan & Oates 2017), the strongest plain supervised baseline in the
review of Ismail Fawaz et al. (2019): three residual blocks of three convolutions (kernels 8, 5, 3) with batch norm
and ReLU, 64 / 128 / 128 filters, global average pooling over time, softmax. Trained from scratch, all parameters.
"""
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        layers = []
        for k, (a, b) in zip((8, 5, 3), ((c_in, c_out), (c_out, c_out), (c_out, c_out))):
            layers += [nn.Conv1d(a, b, k, padding="same"), nn.BatchNorm1d(b), nn.ReLU()]
        self.body = nn.Sequential(*layers[:-1])  # the last ReLU comes after the sum
        self.skip = nn.Sequential(nn.Conv1d(c_in, c_out, 1), nn.BatchNorm1d(c_out))
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.body(x) + self.skip(x))


class ResNet1D(nn.Module):
    def __init__(self, channels, n_classes, filters=(64, 128, 128)):
        super().__init__()
        blocks, c = [], channels
        for f in filters:
            blocks.append(Block(c, f))
            c = f
        self.blocks = nn.Sequential(*blocks)
        self.out = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.out(self.blocks(x).mean(-1))
