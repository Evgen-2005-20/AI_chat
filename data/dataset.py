import os

import cv2
import torch
from torch.utils.data import Dataset
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(BASE_DIR, "color-names", "versions", "1", "color_names.csv"))
df = df.drop_duplicates(subset="Name")
names = df["Name"].tolist()
name_to_idx = {name: idx for idx, name in enumerate(names)}

class ColorDataset(Dataset):
    def __init__(self, img_dir, name_to_idx, transform=None):
        self.img_dir = img_dir
        self.name_to_idx = name_to_idx
        self.transform = transform

        self.images = []
        self.labels = []

        for filename in os.listdir(img_dir):
            color_name = filename.replace(".png", "")
            self.images.append(os.path.join(img_dir, filename))
            self.labels.append(name_to_idx[color_name])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = cv2.imread(image_path)
        image_t = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        res = torch.tensor(image_t, dtype=torch.float32)/255.0
        res = res.permute(2,0,1)

        label = self.labels[idx]
        label = torch.tensor(label, dtype=torch.long)

        return res, label

