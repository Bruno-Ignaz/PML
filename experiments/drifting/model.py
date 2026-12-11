import math
from torch import nn


class Model(nn.Module):
    def __init__(self, noise_dim=32, hidden=256, depth=3, out_shape: int | tuple[int] =2):
        super().__init__()
        if min(noise_dim, hidden, depth) < 1:
            raise ValueError('Invalid model hyperparameters')

        self.noise_dim = noise_dim
        self.out_shape = (out_shape,) if isinstance(out_shape, int) else tuple(out_shape)

        layers = [nn.Linear(noise_dim, hidden), nn.SiLU()]

        for _ in range(depth-1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]

        layers += [nn.Linear(hidden, math.prod(self.out_shape))]
        self.net = nn.Sequential(*layers)

    def forward(self, eps):
        return self.net(eps).view(len(eps), *self.out_shape)
