import os

import numpy as np
import pandas as pd
import cv2

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class GeneratePicture:
    def __init__(self, w, h, c):
        self.w = w
        self.h = h
        self.c = c

    def generate_picture(self, color : list, color_name : str):
        image = np.full((self.w, self.h, self.c), color, dtype=np.uint8)

        img_dir = os.path.join(BASE_DIR, "color_img")
        os.makedirs(img_dir, exist_ok=True)
        cv2.imwrite(os.path.join(img_dir, f"{color_name}.png"), image)


class LoadData:
    def __init__(self):
        self.__df = pd.read_csv(os.path.join(BASE_DIR, "color-names", "versions", "1", "color_names.csv"))

    def load_rgb(self):
        result = self.__df[["Name", "Red (8 bit)", "Green (8 bit)", "Blue (8 bit)"]]

        return result