
import torch
import numpy as np

class MiDaSLarge:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.hub.load("intel-isl/MiDaS", "DPT_Large")
        self.model.to(self.device).eval()
        self.transforms = torch.hub.load("intel-isl/MiDaS", "transforms").dpt_transform

    def predict(self, rgb):
        inp = self.transforms(rgb).to(self.device)
        with torch.no_grad():
            pred = self.model(inp)
            pred = torch.nn.functional.interpolate(
                pred.unsqueeze(1),
                size=rgb.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()
        depth = pred.cpu().numpy()
        depth -= depth.min()
        depth /= depth.max() + 1e-6
        return depth.astype("float32")

GLOBAL_MIDAS = MiDaSLarge()
