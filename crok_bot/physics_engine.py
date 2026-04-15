"""
Headless physics engine for Crokinole.
Replicates the physics from crokinole.py's _tick() method exactly,
but runs synchronously without any Tkinter dependency.
"""

import math
import copy
from dataclasses import dataclass, field
from .board_state import (CENTER, BOARD_RADIUS, HOLE_RADIUS, STARTING_LINE_RADIUS,
                          DISC_RADIUS, PEG_RADIUS, FRICTION, MIN_SPEED, PEGS,
                          DiscState)


@dataclass
class SimDisc:
    """A disc in the simulation with velocity."""
    x: float
    y: float
    player: int
    vx: float = 0.0
    vy: float = 0.0
    active: bool = True
    sunk: bool = False
    was_hit: bool = False

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def dist_from_center(self) -> float:
        return math.hypot(self.x - CENTER, self.y - CENTER)


@dataclass
class SimResult:
    """Result of a physics simulation."""
    final_discs: list[SimDisc]       # all discs after simulation
    shot_disc: SimDisc               # the disc that was shot
    opponent_hit: bool = False       # was any opponent disc struck?
    any_own_hit: bool = False        # were any of shooter's own discs struck?
    own_discs_hit: list[int] = field(default_factory=list)  # indices of own discs hit


def simulate_shot(board_discs: list[DiscState], shot_x: float, shot_y: float,
                  shot_vx: float, shot_vy: float, player: int,
                  max_frames: int = 2000) -> SimResult:
    """
    Run physics simulation to completion.

    Args:
        board_discs: Current disc positions on the board (stationary).
        shot_x, shot_y: Starting position of the shot disc.
        shot_vx, shot_vy: Initial velocity of the shot disc.
        player: Which player is shooting (1 or 2).
        max_frames: Safety limit on simulation frames.

    Returns:
        SimResult with final disc positions and collision metadata.
    """
    opp = 2 if player == 1 else 1

    # Create simulation discs from board state
    discs: list[SimDisc] = []
    for ds in board_discs:
        discs.append(SimDisc(x=ds.x, y=ds.y, player=ds.player))

    # Add the shot disc
    shot_disc = SimDisc(x=shot_x, y=shot_y, player=player,
                        vx=shot_vx, vy=shot_vy)
    discs.append(shot_disc)
    shot_idx = len(discs) - 1

    # Run physics loop
    for _ in range(max_frames):
        any_moving = False

        # Movement, friction, boundary checks
        for d in discs:
            if not d.active or d.speed <= MIN_SPEED:
                d.vx = d.vy = 0.0
                continue

            d.x += d.vx
            d.y += d.vy
            d.vx *= FRICTION
            d.vy *= FRICTION

            dist_c = d.dist_from_center()

            # Center hole
            if dist_c < HOLE_RADIUS:
                d.active = False
                d.sunk = True
                continue

            # Off the board - into the gutter
            if dist_c + DISC_RADIUS > BOARD_RADIUS:
                d.active = False
                d.vx = d.vy = 0.0
                continue

            if d.speed > MIN_SPEED:
                any_moving = True

        # Disc-disc collisions
        active_discs = [d for d in discs if d.active]
        for i in range(len(active_discs)):
            for j in range(i + 1, len(active_discs)):
                a, b = active_discs[i], active_discs[j]
                dx = b.x - a.x
                dy = b.y - a.y
                dist = math.hypot(dx, dy)
                min_dist = DISC_RADIUS * 2
                if dist < min_dist and dist > 0:
                    nx, ny = dx / dist, dy / dist
                    rel = (a.vx - b.vx) * nx + (a.vy - b.vy) * ny
                    if rel > 0:
                        a.vx -= rel * nx
                        a.vy -= rel * ny
                        b.vx += rel * nx * 0.85
                        b.vy += rel * ny * 0.85
                        a.was_hit = True
                        b.was_hit = True
                        any_moving = True
                    overlap = min_dist - dist
                    a.x -= nx * overlap / 2
                    a.y -= ny * overlap / 2
                    b.x += nx * overlap / 2
                    b.y += ny * overlap / 2

        # Disc-peg collisions
        for d in discs:
            if not d.active:
                continue
            for px, py in PEGS:
                dx = d.x - px
                dy = d.y - py
                dist = math.hypot(dx, dy)
                min_dist = DISC_RADIUS + PEG_RADIUS
                if dist < min_dist and dist > 0:
                    nx, ny = dx / dist, dy / dist
                    dot = d.vx * nx + d.vy * ny
                    if dot < 0:
                        d.vx -= 2 * dot * nx * 0.7
                        d.vy -= 2 * dot * ny * 0.7
                        any_moving = True
                    overlap = min_dist - dist
                    d.x += nx * overlap
                    d.y += ny * overlap

        if not any_moving:
            break

    # Analyze results
    opponent_hit = any(d.was_hit for d in discs if d.player == opp)
    own_hit_indices = [i for i, d in enumerate(discs)
                       if d.player == player and i != shot_idx and d.was_hit]

    return SimResult(
        final_discs=discs,
        shot_disc=discs[shot_idx],
        opponent_hit=opponent_hit,
        any_own_hit=len(own_hit_indices) > 0,
        own_discs_hit=own_hit_indices,
    )
