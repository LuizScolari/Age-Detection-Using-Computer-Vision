import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T

from src.common.config import ROOT

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]     # ImageNet


def make_transforms(size=112):
    train_tf = T.Compose([
        T.ToImage(),
        T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.RandomRotation(10)], p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEAN, STD),
    ])
    eval_tf = T.Compose([T.ToImage(), T.Resize(size, antialias=True),
                         T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    return train_tf, eval_tf


def load_faces(paths):
    """Decodifica todos os rostos 128x128 uma vez, em RGB (o OpenCV lê BGR). ~25 mil rostos = ~1,2 GB."""
    return np.stack([cv2.cvtColor(cv2.imread(str(ROOT / p)), cv2.COLOR_BGR2RGB) for p in paths])


class FaceDataset(Dataset):
    def __init__(self, images, ages, transform):
        self.images, self.ages, self.transform = images, torch.as_tensor(ages, dtype=torch.float32), transform

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, i):
        return self.transform(self.images[i]), self.ages[i]
