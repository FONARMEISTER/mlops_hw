from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def _resolve_img_path(root_dir: Path, file_name: str) -> Path:
    candidate = root_dir / file_name
    if candidate.exists():
        return candidate

    fname_only = Path(file_name).name
    for subdir in root_dir.iterdir():
        if subdir.is_dir():
            alt = subdir / fname_only
            if alt.exists():
                return alt
    return candidate


class ImageDataset(Dataset):
    def __init__(self, csv_file: str, root_dir: str, transform=None):
        self.data = pd.read_csv(csv_file)
        self.root_dir = Path(root_dir)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = _resolve_img_path(self.root_dir, self.data.iloc[idx]["file_name"])
        image = Image.open(img_path).convert("RGB")
        label = int(self.data.iloc[idx]["label"])
        if self.transform:
            image = self.transform(image)
        return image, label


_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=_MEAN, std=_STD),
])


def make_loaders(train_csv, train_dir, test_csv, test_dir, batch_size=32, num_workers=4):
    train_ds = ImageDataset(train_csv, train_dir, transform=train_transform)
    test_ds  = ImageDataset(test_csv,  test_dir,  transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, test_loader, train_ds, test_ds
