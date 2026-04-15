"""Shot parameterization for the Crokinole AI."""

from dataclasses import dataclass
import math
from .board_state import (CENTER, STARTING_LINE_RADIUS, P1_ARC_CENTER,
                          P2_ARC_CENTER, QUADRANT_HALF)


@dataclass
class Shot:
    """A shot defined by position on the shooting arc, angle offset, and power."""
    position: float   # -100 to 100 (where on the quadrant arc)
    angle: float      # -80 to 80 degrees (offset from center-aim direction)
    power: float      # 5 to 100

    def get_start_xy(self, player: int) -> tuple[float, float, float]:
        """Return (x, y, arc_angle) for the disc starting position."""
        pos_pct = self.position / 100.0
        if player == 1:
            arc_angle = P1_ARC_CENTER + pos_pct * QUADRANT_HALF
        else:
            arc_angle = P2_ARC_CENTER + pos_pct * QUADRANT_HALF
        sx = CENTER + STARTING_LINE_RADIUS * math.cos(arc_angle)
        sy = CENTER + STARTING_LINE_RADIUS * math.sin(arc_angle)
        return sx, sy, arc_angle

    def get_aim_rad(self, player: int) -> float:
        """Return the aim direction in radians."""
        sx, sy, _ = self.get_start_xy(player)
        base_rad = math.atan2(CENTER - sy, CENTER - sx)
        return base_rad + math.radians(self.angle)

    def get_velocity(self, player: int) -> tuple[float, float]:
        """Return (vx, vy) for the shot."""
        aim_rad = self.get_aim_rad(player)
        speed = self.power * 0.18
        return speed * math.cos(aim_rad), speed * math.sin(aim_rad)

    def clamp(self) -> "Shot":
        """Return a copy with parameters clamped to valid ranges."""
        return Shot(
            position=max(-100, min(100, self.position)),
            angle=max(-80, min(80, self.angle)),
            power=max(5, min(100, self.power)),
        )
