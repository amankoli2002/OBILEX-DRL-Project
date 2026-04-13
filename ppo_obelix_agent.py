
import os, numpy as np, torch, torch.nn as nn
OBS_DIM  = 18
ACTIONS  = ["L45", "L22", "FW", "R22", "R45"]
HIDDEN   = 256
_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "weights5.pth")

class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(OBS_DIM, HIDDEN), nn.Tanh(),
            nn.Linear(HIDDEN, HIDDEN),  nn.Tanh(),
        )
        self.actor  = nn.Linear(HIDDEN, len(ACTIONS))
        self.critic = nn.Linear(HIDDEN, 1)
    def forward(self, x):
        h = self.shared(x)
        return torch.clamp(self.actor(h), -20, 20), self.critic(h).squeeze(-1)

_model = _Net()
_model.load_state_dict(torch.load(_WEIGHTS, map_location="cpu"))
_model.eval()
_rq = []

def _any(o, s): return bool(np.any(o[s].astype(bool)))
def _det(o):    return _any(o, slice(0, 17))
def _stk(o):    return bool(o[17])

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _rq
    if _stk(obs) and not _rq:
        _rq = ["L45", "FW", "FW"]
    if _rq:
        return _rq.pop(0)
    if not _det(obs):
        r = rng.random()
        return "FW" if r < 0.80 else ("L22" if r < 0.90 else "R22")
    with torch.no_grad():
        logits, _ = _model(torch.FloatTensor(obs).unsqueeze(0))
    return ACTIONS[logits.argmax(-1).item()]
