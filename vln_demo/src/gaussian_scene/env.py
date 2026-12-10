"""Shared simulator types and map drawing."""

import math
from dataclasses import dataclass

import numpy as np

def draw_agent_arrow(draw, center, heading_tip, radius: float = 8.0) -> None:
    """Draw an R2R-like agent arrow centred at ``center``.

    ``heading_tip`` only supplies the direction; the separately drawn yellow
    one-metre ruler remains responsible for showing scale.
    """
    cx, cy = center
    dx, dy = heading_tip[0] - cx, heading_tip[1] - cy
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    ring = radius + 1.0
    draw.ellipse([cx - ring, cy - ring, cx + ring, cy + ring],
                 fill=(238, 240, 242), outline=(80, 86, 94), width=1)
    front = (cx + ux * radius, cy + uy * radius)
    left = (cx - ux * radius * 0.68 + px * radius * 0.62,
            cy - uy * radius * 0.68 + py * radius * 0.62)
    notch = (cx - ux * radius * 0.20, cy - uy * radius * 0.20)
    right = (cx - ux * radius * 0.68 - px * radius * 0.62,
             cy - uy * radius * 0.68 - py * radius * 0.62)
    draw.polygon([front, left, notch, right], fill=(55, 105, 200))


# ----------------------------------------------------------------------------
# habitat look-alikes (only the attributes vln_demo actually reads)
# ----------------------------------------------------------------------------
@dataclass
class Actuation:
    amount: float


@dataclass
class ActionSpec:
    name: str
    actuation: Actuation


@dataclass
class AgentConfig:
    action_space: dict[int, ActionSpec]
    height: float = 1.5
    radius: float = 0.1
    sensor_height: float = 1.25


@dataclass
class Quaternion:
    w: float
    x: float
    y: float
    z: float


@dataclass
class AgentState:
    position: np.ndarray
    rotation: Quaternion


@dataclass
class Agent:
    agent_config: AgentConfig


@dataclass
class Instruction:
    """habitat's episode instruction object, of which only the text is read."""

    instruction_text: str
