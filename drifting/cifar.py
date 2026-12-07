import torch
from torchvision.datasets import CIFAR10


def load_cifar10(root='data', train=True, download=True):
    data = CIFAR10(root, train=train, download=download)
    images = torch.from_numpy(data.data).permute(0, 3, 1, 2).contiguous()
    return images, torch.tensor(data.targets)


def to_model(images):
    return images.float().div(127.5).sub(1)


def to_unit(x):
    return x.clamp(-1, 1).add(1).div(2)


class UnitBatches:
    def __init__(self, images, batch_size=500):
        self.images = images
        self.batch_size = batch_size

    def __iter__(self):
        for i in range(0, len(self.images), self.batch_size):
            yield self.images[i:i + self.batch_size].float().div(255)


class ClassSampler:
    def __init__(self, images, labels, flip=True, device='cpu'):
        counts = torch.bincount(labels)
        if counts.min() != counts.max():
            raise ValueError('ClassSampler expects the same number of images per class')
        self.images = images.to(device)
        self.index = torch.argsort(labels, stable=True).view(len(counts), -1).to(device)
        self.flip = flip

    def sample(self, classes, count, generator=None):
        device = self.index.device
        classes = torch.as_tensor(classes, device=device)
        weights = torch.ones(len(classes), self.index.shape[1], device=device)
        picks = self.index[classes].gather(1, torch.multinomial(weights, count, generator=generator))
        x = to_model(self.images[picks])
        if self.flip:
            mirror = torch.rand(picks.shape, device=device, generator=generator) < 0.5
            x = torch.where(mirror[..., None, None, None], x.flip(-1), x)
        return x
