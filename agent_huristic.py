from typing import Sequence
import numpy as np

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

recovery_queue = []
last_action = "FW"
persistence_counter = 0

def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global recovery_queue, last_action, persistence_counter

    left_active = np.any(obs[0:4].astype(bool))
    front_active = np.any(obs[4:12].astype(bool))
    right_active = np.any(obs[12:16].astype(bool))
    ir_active = bool(obs[16])
    is_stuck = bool(obs[17])


    if is_stuck or len(recovery_queue) > 0:
        if is_stuck and len(recovery_queue) == 0:
            recovery_queue = ["L45", "FW"]
        
        if len(recovery_queue) > 0:
            action = recovery_queue.pop(0)
            return action

    if ir_active or front_active or bool(obs[17]):
        last_action = "FW"
        persistence_counter = 5
        return "FW"

    elif left_active:
        last_action = "L22"
        persistence_counter = 3
        return "L22"

    elif right_active:
        last_action = "R22"
        persistence_counter = 3
        return "R22"
    else:
       
        if persistence_counter > 0:
            persistence_counter -= 1
            return last_action

        if rng.random() < 0.80:
            return "FW"
        else:
            return ACTIONS[rng.choice([0, 4])]