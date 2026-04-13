import os
import numpy as np
import torch
import torch.nn as nn
from typing import Sequence

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")
N_ACTIONS = len(ACTIONS)

_DELTA = {"L45": 45.0, "L22": 22.5, "FW": 0.0, "R22": -22.5, "R45": -45.0}


class _DuelingNet(nn.Module):
    def __init__(self, in_dim=20, out_dim=N_ACTIONS, h_dim=(128, 128)):
        super().__init__()
        layers, prev = [], in_dim
        for h in h_dim:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.shared = nn.Sequential(*layers)

        self.value_stream = nn.Sequential(
            nn.Linear(prev, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(prev, 64), nn.ReLU(),
            nn.Linear(64, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.shared(x)
        V = self.value_stream(x)
        A = self.advantage_stream(x)
        return V + A - A.mean(dim=1, keepdim=True)


_net          = None   
_facing_angle = 0.0    
_last_action  = None  


def _load_once():
    global _net
    if _net is not None:
        return
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights3.pth")
    _net = _DuelingNet()
    _net.load_state_dict(torch.load(path, map_location="cpu"))
    _net.eval()

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _facing_angle, _last_action

    _load_once()

    if _last_action is not None:
        _facing_angle += _DELTA[_last_action]

    rad = np.deg2rad(_facing_angle)
    aug_obs = np.append(obs, [np.sin(rad), np.cos(rad)]).astype(np.float32)

    obs_t = torch.from_numpy(aug_obs).unsqueeze(0)
    with torch.no_grad():
        action_idx = int(_net(obs_t).argmax(dim=1).item())

    action = ACTIONS[action_idx]
    _last_action = action
    return action