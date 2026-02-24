import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import os
from data.dataset import ColorDataset, name_to_idx, BASE_DIR
from torch.utils.data import DataLoader

dataset = ColorDataset(img_dir=os.path.join(BASE_DIR, "color_img"), name_to_idx=name_to_idx)
dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
idx_to_name = {v: k for k, v in name_to_idx.items()}

H, W = 32, 32

class ColorCNN(nn.Module):
    def __init__(self, num_classes):
        super(ColorCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * (H // 4) * (W // 4), 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

device = torch.device("cpu")
num_classes = len(name_to_idx)
model = ColorCNN(num_classes).to(device)
model.load_state_dict(torch.load("model/color_model.pth", map_location=device))
model.eval()

def predict_color(input_data):
    if isinstance(input_data, np.ndarray):
        if input_data.ndim == 3:
            avg_color = input_data.mean(axis=(0,1)).astype(int)
        else:
            raise ValueError("Image must have shape HxWx3")
    else:
        avg_color = np.array(input_data)

    img = np.full((32, 32, 3), avg_color, dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_tensor = torch.tensor(img, dtype=torch.float32) / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        predicted_idx = torch.argmax(output, dim=1).item()

    return idx_to_name[predicted_idx]