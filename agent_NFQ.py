import torch
import torch.nn as nn
import numpy as np
import os

class NFQNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(18, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 5)
        )
    def forward(self, x): return self.layers(x)

_MODEL = None
ACTIONS = ("L45", "L22", "FW", "R22", "R45")

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _MODEL
    if _MODEL is None:
        _MODEL = NFQNet()
        path = os.path.join(os.path.dirname(__file__), "weights4.pth")
        if os.path.exists(path):
            _MODEL.layers.load_state_dict(torch.load(path, map_location="cpu"))
        _MODEL.eval()

    obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action_idx = torch.argmax(_MODEL(obs_t)).item()
    return ACTIONS[action_idx]