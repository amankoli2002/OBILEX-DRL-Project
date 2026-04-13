import os
import torch
import torch.nn as nn
import numpy as np

ACTIONS = ("L45", "L22", "FW", "R22", "R45")

_MODEL = None
recovery_queue = []
last_action = "FW"
persistence_counter = 0

class DuelingNet(nn.Module):
    def __init__(self, input_dim=18, output_dim=5):
        super(DuelingNet, self).__init__()
        self.feature_layer = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        self.value_stream = nn.Linear(64, 1)
        self.advantage_stream = nn.Linear(64, output_dim)

    def forward(self, x):
        features = self.feature_layer(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        return value + (advantages - advantages.mean(dim=1, keepdim=True))

def _load_model():
    global _MODEL
    if _MODEL is None:
        device = torch.device("cpu")
        model = DuelingNet()
        weights_path = os.path.join(os.path.dirname(__file__), "weights.pth")
        if os.path.exists(weights_path):
            model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
        _MODEL = model
    return _MODEL

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global recovery_queue, last_action, persistence_counter

    obs_sum = np.sum(obs[0:17])
    is_stuck = bool(obs[17])

    if is_stuck or len(recovery_queue) > 0:
        if is_stuck and len(recovery_queue) == 0:
            recovery_queue = ["L45", "FW"]
        
        if len(recovery_queue) > 0:
            action = recovery_queue.pop(0)
            return action

    if obs_sum > 0:
        model = _load_model()
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            q_values = model(obs_t)
            action_idx = torch.argmax(q_values).item()
        
        action = ACTIONS[action_idx]
        
        last_action = action
        persistence_counter = 5 if action == "FW" else 3
        return action

    else:
        if persistence_counter > 0:
            persistence_counter -= 1
            return last_action
        if rng.random() < 0.80:
            return "FW"
        else:
            return ACTIONS[rng.choice([0, 4])]