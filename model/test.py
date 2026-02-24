import torch
import cv2
import numpy as np
from model import model, name_to_idx

idx_to_name = {v: k for k, v in name_to_idx.items()}

def predict_color(color):
    img = np.full((32, 32, 3), color, dtype=np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_tensor = torch.tensor(img, dtype=torch.float32) / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        predicted_idx = torch.argmax(output, dim=1).item()

    return idx_to_name[predicted_idx]