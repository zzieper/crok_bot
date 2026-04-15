"""Board state representation for the Crokinole AI."""

from dataclasses import dataclass, field
import math

# Mirror constants from crokinole.py (must stay in sync)
CANVAS_SIZE = 700
CENTER = CANVAS_SIZE // 2
BOARD_RADIUS = 300
STARTING_LINE_RADIUS = 280
ZONE_15_RADIUS = 80
ZONE_10_RADIUS = 150
ZONE_5_RADIUS = 220
HOLE_RADIUS = 15
PEG_RING_RADIUS = 80
PEG_RADIUS = 6
NUM_PEGS = 8
DISC_RADIUS = 14
FRICTION = 0.982
MIN_SPEED = 0.25

P1_ARC_CENTER = 3 * math.pi / 2
P2_ARC_CENTER = math.pi / 2
QUADRANT_HALF = math.pi / 4


def get_pegs() -> list[tuple[float, float]]:
    """Return peg positions (must match crokinole.py)."""
    pegs = []
    for i in range(NUM_PEGS):
        a = 2 * math.pi * i / NUM_PEGS + math.pi / 8
        pegs.append((CENTER + PEG_RING_RADIUS * math.cos(a),
                      CENTER + PEG_RING_RADIUS * math.sin(a)))
    return pegs


PEGS = get_pegs()


@dataclass
class DiscState:
    """Snapshot of a single disc on the board (stationary, between turns)."""
    x: float
    y: float
    player: int  # 1 or 2

    def dist_from_center(self) -> float:
        return math.hypot(self.x - CENTER, self.y - CENTER)

    def zone_score(self) -> int:
        """Score this disc based on position. Line-touching = lesser value."""
        dist = self.dist_from_center()
        disc_outer = dist + DISC_RADIUS
        if disc_outer <= ZONE_15_RADIUS:
            return 15
        if dist <= ZONE_15_RADIUS:
            return 10
        if disc_outer <= ZONE_10_RADIUS:
            return 10
        if dist <= ZONE_10_RADIUS:
            return 5
        if disc_outer <= ZONE_5_RADIUS:
            return 5
        if dist <= ZONE_5_RADIUS:
            return 5
        if dist - DISC_RADIUS <= STARTING_LINE_RADIUS:
            return 5
        return 0


@dataclass
class BoardState:
    """Complete snapshot of the board between turns."""
    discs: list[DiscState] = field(default_factory=list)
    current_player: int = 1
    discs_remaining: dict = field(default_factory=lambda: {1: 12, 2: 12})
    twenties_scored: dict = field(default_factory=lambda: {1: 0, 2: 0})
    game_score: dict = field(default_factory=lambda: {1: 0, 2: 0})

    def opponent(self) -> int:
        return 2 if self.current_player == 1 else 1

    def opponent_discs(self) -> list[DiscState]:
        opp = self.opponent()
        return [d for d in self.discs if d.player == opp]

    def own_discs(self) -> list[DiscState]:
        return [d for d in self.discs if d.player == self.current_player]

    def has_opponent_discs(self) -> bool:
        return len(self.opponent_discs()) > 0

    def is_free_shot(self) -> bool:
        return not self.has_opponent_discs()

    def board_points(self, player: int) -> int:
        """Total points for a player from discs currently on the board."""
        return sum(d.zone_score() for d in self.discs if d.player == player)

    def total_round_points(self, player: int) -> int:
        """Points including set-aside 20s."""
        return self.board_points(player) + self.twenties_scored.get(player, 0) * 20

    @classmethod
    def from_game(cls, game) -> "BoardState":
        """Extract board state from a live CrokinoleGame instance."""
        discs = []
        for d in game.discs:
            if d.active:
                discs.append(DiscState(x=d.x, y=d.y, player=d.player))
        return cls(
            discs=discs,
            current_player=game.current_player,
            discs_remaining=dict(game.discs_remaining),
            twenties_scored=dict(game.twenties_scored),
            game_score=dict(game.game_score),
        )
