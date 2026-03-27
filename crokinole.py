"""
Crokinole Simulator
A 2D Python/Tkinter implementation of the board game Crokinole with full rules.

Rules implemented:
- Must-hit-opponent-disc rule (when opponent discs are on the board)
- Free shot rule (no opponent discs: must reach 15 zone or better)
- 20-hole discs removed and set aside for end-of-round scoring
- Discs touching the starting line are removed after each shot
- Line-touching = lesser value
- Difference scoring per round
- First to 100 points wins
- Bounce-back rule (off-board disc that returns is removed, but damage stays)
"""

import tkinter as tk
from tkinter import ttk
import math

# ── Board geometry (all in canvas pixels) ────────────────────────────
CANVAS_SIZE = 700
CENTER = CANVAS_SIZE // 2
BOARD_RADIUS = 300           # outer boundary
STARTING_LINE_RADIUS = 280   # the starting/shooting line
ZONE_15_RADIUS = 80          # inside pegs = 15 zone outer edge
ZONE_10_RADIUS = 150         # 10 zone outer edge
ZONE_5_RADIUS = 220          # 5 zone outer edge
HOLE_RADIUS = 15             # center 20 hole
ZONE_RADII = [BOARD_RADIUS, STARTING_LINE_RADIUS, ZONE_5_RADIUS,
              ZONE_10_RADIUS, ZONE_15_RADIUS, HOLE_RADIUS]
PEG_RING_RADIUS = 80        # pegs sit on the 15/10 boundary
PEG_RADIUS = 6
NUM_PEGS = 8
DISC_RADIUS = 14
BASELINE_OFFSET = 250        # distance from center to shooting position
FRICTION = 0.982
MIN_SPEED = 0.25
FPS_DELAY = 14               # ms between animation frames (~70 fps)
WINNING_SCORE = 100


class Disc:
    """A single playing disc on the board."""
    def __init__(self, x, y, player, vx=0.0, vy=0.0):
        self.x = x
        self.y = y
        self.player = player      # 1 or 2
        self.vx = vx
        self.vy = vy
        self.active = True        # still on the board surface
        self.sunk = False         # fell into center 20 hole
        self.was_hit = False      # was this disc struck during this shot?

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)

    @property
    def moving(self):
        return self.active and self.speed > MIN_SPEED

    def dist_from_center(self):
        return math.hypot(self.x - CENTER, self.y - CENTER)


class CrokinoleGame:
    """Main game class – builds UI, runs physics, tracks score."""

    def __init__(self, root):
        self.root = root
        self.root.title("Crokinole Simulator")
        self.root.resizable(False, False)

        # Peg positions (computed once)
        self.pegs = []
        for i in range(NUM_PEGS):
            a = 2 * math.pi * i / NUM_PEGS + math.pi / 8  # offset so pegs don't block center
            self.pegs.append((CENTER + PEG_RING_RADIUS * math.cos(a),
                              CENTER + PEG_RING_RADIUS * math.sin(a)))

        self.discs: list[Disc] = []
        self.current_player = 1
        self.round_starter = 1
        self.discs_remaining = {1: 12, 2: 12}
        self.twenties_scored = {1: 0, 2: 0}   # 20s set aside this round
        self.game_score = {1: 0, 2: 0}        # cumulative game score
        self.round_number = 1
        self.animating = False
        self.shot_disc = None                  # the disc just shot
        self.game_over = False

        self._build_ui()
        self._draw()

    # ── UI ────────────────────────────────────────────────────────────
    def _build_ui(self):
        frame = tk.Frame(self.root)
        frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="#1a3d0c", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)

        ctrl = tk.Frame(frame, width=240, padx=14, pady=10, bg="#2b2b2b")
        ctrl.pack(side=tk.RIGHT, fill=tk.Y)

        def label(text, **kw):
            kw.setdefault("fg", "white")
            kw.setdefault("bg", "#2b2b2b")
            return tk.Label(ctrl, text=text, **kw)

        label("CROKINOLE", font=("Arial", 16, "bold")).pack(pady=(0, 6))

        # Game score (cumulative)
        label("Game Score (first to 100)", font=("Arial", 9), fg="#aaa").pack()
        self.game_score_lbl = label("P1: 0    P2: 0", font=("Consolas", 13, "bold"))
        self.game_score_lbl.pack()

        # Round info
        self.round_lbl = label("Round 1", font=("Arial", 11, "bold"), fg="#ffcc44")
        self.round_lbl.pack(pady=(6, 2))

        self.turn_lbl = label("Player 1's Turn", font=("Arial", 12, "bold"),
                              fg="#5599ff")
        self.turn_lbl.pack(pady=4)

        self.discs_lbl = label("Discs left — P1: 12  P2: 12", font=("Arial", 10))
        self.discs_lbl.pack()

        self.twenties_lbl = label("20s this round — P1: 0  P2: 0",
                                  font=("Arial", 10), fg="#ffcc44")
        self.twenties_lbl.pack(pady=(2, 0))

        # Angle
        label("Angle (°)", font=("Arial", 11)).pack(pady=(14, 2))
        label("← left   0 = straight   right →", font=("Arial", 8),
              fg="#aaa").pack()
        self.angle_var = tk.DoubleVar(value=0)
        ttk.Scale(ctrl, from_=-80, to=80, variable=self.angle_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.angle_disp = label("0.0°", font=("Consolas", 10))
        self.angle_disp.pack()
        self.angle_var.trace_add("write", self._on_controls_changed)

        # Power
        label("Power", font=("Arial", 11)).pack(pady=(10, 2))
        self.power_var = tk.DoubleVar(value=50)
        ttk.Scale(ctrl, from_=5, to=100, variable=self.power_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.power_disp = label("50", font=("Consolas", 10))
        self.power_disp.pack()
        self.power_var.trace_add("write", self._on_controls_changed)

        # Shoot
        self.shoot_btn = tk.Button(ctrl, text="SHOOT!", font=("Arial", 14, "bold"),
                                   bg="#cc3333", fg="white", activebackground="#ff4444",
                                   width=14, height=2, command=self._shoot)
        self.shoot_btn.pack(pady=14)

        tk.Button(ctrl, text="New Game", font=("Arial", 10),
                  command=self._reset_game).pack()

        self.status_lbl = label("", font=("Arial", 10), wraplength=200,
                                justify=tk.CENTER, fg="#ffdd66")
        self.status_lbl.pack(pady=10)

        # Scoring legend
        label("── Scoring Zones ──", font=("Arial", 9, "bold"), fg="#aaa").pack(pady=(6, 2))
        label("Center hole  = 20 pts (removed)", font=("Arial", 9), fg="#aaa").pack()
        label("Inner ring     = 15 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Middle ring   = 10 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Outer ring     =  5 pts", font=("Arial", 9), fg="#aaa").pack()

        label("── Rules ──", font=("Arial", 9, "bold"), fg="#aaa").pack(pady=(8, 2))
        label("• Must hit opponent disc\n  if any are on the board",
              font=("Arial", 8), fg="#888").pack()
        label("• No opponent discs?\n  Must reach 15 zone",
              font=("Arial", 8), fg="#888").pack()
        label("• Difference scoring\n  per round",
              font=("Arial", 8), fg="#888").pack()

    def _on_controls_changed(self, *_):
        self.angle_disp.config(text=f"{self.angle_var.get():.1f}°")
        self.power_disp.config(text=f"{self.power_var.get():.0f}")
        if not self.animating:
            self._draw()

    # ── Drawing ───────────────────────────────────────────────────────
    def _draw(self):
        c = self.canvas
        c.delete("all")

        # Outer ditch area
        c.create_oval(CENTER - BOARD_RADIUS - 20, CENTER - BOARD_RADIUS - 20,
                      CENTER + BOARD_RADIUS + 20, CENTER + BOARD_RADIUS + 20,
                      fill="#3a2a1a", outline="#2a1a0a", width=3)

        # Board zones (outside-in)
        # Outer board (between board edge and starting line) - ditch-adjacent
        c.create_oval(CENTER - BOARD_RADIUS, CENTER - BOARD_RADIUS,
                      CENTER + BOARD_RADIUS, CENTER + BOARD_RADIUS,
                      fill="#6b4226", outline="#4a2e18", width=2)

        # 5-point zone (starting line to 5/10 boundary)
        c.create_oval(CENTER - STARTING_LINE_RADIUS, CENTER - STARTING_LINE_RADIUS,
                      CENTER + STARTING_LINE_RADIUS, CENTER + STARTING_LINE_RADIUS,
                      fill="#c4a55a", outline="#8a7230", width=2)

        # 10-point zone
        c.create_oval(CENTER - ZONE_5_RADIUS, CENTER - ZONE_5_RADIUS,
                      CENTER + ZONE_5_RADIUS, CENTER + ZONE_5_RADIUS,
                      fill="#991111", outline="#660a0a", width=2)

        # 15-point zone (inside pegs)
        c.create_oval(CENTER - ZONE_10_RADIUS, CENTER - ZONE_10_RADIUS,
                      CENTER + ZONE_10_RADIUS, CENTER + ZONE_10_RADIUS,
                      fill="#c4a55a", outline="#8a7230", width=2)

        # 20-point zone (innermost circle around hole)
        c.create_oval(CENTER - ZONE_15_RADIUS, CENTER - ZONE_15_RADIUS,
                      CENTER + ZONE_15_RADIUS, CENTER + ZONE_15_RADIUS,
                      fill="#116611", outline="#0a440a", width=2)

        # Center hole
        c.create_oval(CENTER - HOLE_RADIUS, CENTER - HOLE_RADIUS,
                      CENTER + HOLE_RADIUS, CENTER + HOLE_RADIUS,
                      fill="#111", outline="#888", width=2)

        # Starting line (prominent)
        c.create_oval(CENTER - STARTING_LINE_RADIUS, CENTER - STARTING_LINE_RADIUS,
                      CENTER + STARTING_LINE_RADIUS, CENTER + STARTING_LINE_RADIUS,
                      outline="#ddd", width=2, dash=(4, 4))

        # Scoring zone lines
        for r in [ZONE_5_RADIUS, ZONE_10_RADIUS, ZONE_15_RADIUS]:
            c.create_oval(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                          outline="#333", width=1)

        # Quadrant lines (show player quadrants)
        c.create_line(CENTER - STARTING_LINE_RADIUS, CENTER,
                      CENTER - BOARD_RADIUS, CENTER, fill="#555", width=1)
        c.create_line(CENTER + STARTING_LINE_RADIUS, CENTER,
                      CENTER + BOARD_RADIUS, CENTER, fill="#555", width=1)

        # Pegs
        for px, py in self.pegs:
            c.create_oval(px - PEG_RADIUS, py - PEG_RADIUS,
                          px + PEG_RADIUS, py + PEG_RADIUS,
                          fill="#c0c0c0", outline="#666", width=1)

        # Score labels on the board
        c.create_text(CENTER, CENTER, text="20", fill="#888", font=("Arial", 9))
        c.create_text(CENTER, CENTER - 55, text="15", fill="white",
                      font=("Arial", 10, "bold"))
        c.create_text(CENTER, CENTER - 115, text="10", fill="white",
                      font=("Arial", 10, "bold"))
        c.create_text(CENTER, CENTER - 185, text="5", fill="#333",
                      font=("Arial", 10, "bold"))

        # Baselines (shooting positions)
        hw = 70  # half-width of the baseline mark
        for player, sign, color in [(1, 1, "#5599ff"), (2, -1, "#ff5555")]:
            by = CENTER + sign * BASELINE_OFFSET
            active = (player == self.current_player and not self.animating)
            lc = color if active else "#555"
            c.create_line(CENTER - hw, by, CENTER + hw, by, fill=lc, width=3)
            c.create_text(CENTER, by + sign * 16, text=f"P{player}",
                          fill=lc, font=("Arial", 10, "bold"))

        # Aim line (preview)
        if not self.animating and not self.game_over:
            angle_deg = self.angle_var.get()
            if self.current_player == 1:
                sx, sy = CENTER, CENTER + BASELINE_OFFSET
                rad = math.radians(-90 + angle_deg)
            else:
                sx, sy = CENTER, CENTER - BASELINE_OFFSET
                rad = math.radians(90 + angle_deg)
            aim_len = 90
            ax = sx + aim_len * math.cos(rad)
            ay = sy + aim_len * math.sin(rad)
            c.create_line(sx, sy, ax, ay, fill="#ffff55", width=2, dash=(6, 4))

        # Discs
        for d in self.discs:
            if not d.active:
                continue
            fill = "#4488ee" if d.player == 1 else "#ee4444"
            outline = "#aaccff" if d.player == 1 else "#ffaaaa"
            c.create_oval(d.x - DISC_RADIUS, d.y - DISC_RADIUS,
                          d.x + DISC_RADIUS, d.y + DISC_RADIUS,
                          fill=fill, outline=outline, width=2)
            c.create_text(d.x, d.y, text=str(d.player), fill="white",
                          font=("Arial", 8, "bold"))

    # ── Helper: opponent discs on the board ────────────────────────────
    def _opponent_discs_on_board(self, player):
        """Return list of active opponent discs currently on the board."""
        opp = 2 if player == 1 else 1
        return [d for d in self.discs if d.active and d.player == opp]

    def _own_discs_on_board(self, player):
        """Return list of active own discs on the board (excluding the shot disc)."""
        return [d for d in self.discs if d.active and d.player == player
                and d is not self.shot_disc]

    # ── Scoring helpers ────────────────────────────────────────────────
    def _disc_zone_score(self, d: Disc) -> int:
        """Score a disc based on its position. Line-touching = lesser value."""
        if not d.active:
            return 0
        dist = d.dist_from_center()
        # Check zones from inside out
        # If disc edge touches a zone line, it scores the lesser value
        disc_inner = dist - DISC_RADIUS  # closest edge to center
        disc_outer = dist + DISC_RADIUS  # farthest edge from center

        # In the 20 zone (inside 15 boundary, but not in hole)
        # Disc must be entirely within the 15-zone boundary to score 15
        # If touching the 15 line, it scores 10
        if disc_outer <= ZONE_15_RADIUS:
            return 15  # entirely within 15 zone
        if dist <= ZONE_15_RADIUS:
            # Disc center in 15 zone but touching boundary = 10
            return 10
        if disc_outer <= ZONE_10_RADIUS:
            return 10  # entirely in 10 zone
        if dist <= ZONE_10_RADIUS:
            return 5   # touching 10/5 boundary
        if disc_outer <= ZONE_5_RADIUS:
            return 5   # entirely in 5 zone
        if dist <= ZONE_5_RADIUS:
            return 5   # partially in 5 zone
        # On or beyond starting line
        if disc_inner <= STARTING_LINE_RADIUS:
            return 5   # touching starting line but center inside
        return 0

    def _tally_round(self):
        """Calculate round scores including set-aside 20s."""
        s = {1: 0, 2: 0}
        for d in self.discs:
            if d.active:
                s[d.player] += self._disc_zone_score(d)
        # Add 20s that were set aside
        s[1] += self.twenties_scored[1] * 20
        s[2] += self.twenties_scored[2] * 20
        return s

    # ── Shooting / physics ────────────────────────────────────────────
    def _shoot(self):
        p = self.current_player
        if self.discs_remaining[p] <= 0 or self.animating or self.game_over:
            return

        angle_deg = self.angle_var.get()
        power = self.power_var.get()

        if p == 1:
            sx, sy = CENTER, CENTER + BASELINE_OFFSET
            rad = math.radians(-90 + angle_deg)
        else:
            sx, sy = CENTER, CENTER - BASELINE_OFFSET
            rad = math.radians(90 + angle_deg)

        speed = power * 0.18
        vx = speed * math.cos(rad)
        vy = speed * math.sin(rad)

        disc = Disc(sx, sy, p, vx, vy)
        self.discs.append(disc)
        self.shot_disc = disc
        self.discs_remaining[p] -= 1

        # Record which opponent discs exist before the shot for hit detection
        self._opponent_discs_before_shot = set(
            id(d) for d in self._opponent_discs_on_board(p)
        )
        self._had_opponent_discs = len(self._opponent_discs_before_shot) > 0

        # Track which discs get hit
        for d in self.discs:
            d.was_hit = False

        # Track discs that have left the board (for bounce-back rule)
        self._left_board = set()

        self.animating = True
        self.shoot_btn.config(state=tk.DISABLED)
        self.status_lbl.config(text="")
        self._tick()

    def _tick(self):
        """One physics frame."""
        any_moving = False

        for d in self.discs:
            if not d.active or d.speed <= MIN_SPEED:
                d.vx = d.vy = 0.0
                continue

            # Move
            d.x += d.vx
            d.y += d.vy

            # Friction
            d.vx *= FRICTION
            d.vy *= FRICTION

            # Center hole – disc falls in (20 points)
            dist_c = d.dist_from_center()
            if dist_c < HOLE_RADIUS:
                d.active = False
                d.sunk = True
                continue

            # Off the board entirely
            if dist_c + DISC_RADIUS > BOARD_RADIUS:
                d.active = False
                self._left_board.add(id(d))
                continue

            # Bounce off board rim (keep disc inside)
            if dist_c + DISC_RADIUS > BOARD_RADIUS - 2:
                nx = (d.x - CENTER) / dist_c
                ny = (d.y - CENTER) / dist_c
                dot = d.vx * nx + d.vy * ny
                if dot > 0:
                    d.vx -= 2 * dot * nx * 0.5
                    d.vy -= 2 * dot * ny * 0.5
                # push inside
                overlap = (dist_c + DISC_RADIUS) - BOARD_RADIUS + 2
                d.x -= nx * overlap
                d.y -= ny * overlap

            if d.speed > MIN_SPEED:
                any_moving = True

        # Disc-disc collisions
        active = [d for d in self.discs if d.active]
        for i in range(len(active)):
            for j in range(i + 1, len(active)):
                a, b = active[i], active[j]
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
                        # Mark both as hit
                        a.was_hit = True
                        b.was_hit = True
                        any_moving = True
                    overlap = min_dist - dist
                    a.x -= nx * overlap / 2
                    a.y -= ny * overlap / 2
                    b.x += nx * overlap / 2
                    b.y += ny * overlap / 2

        # Disc-peg collisions
        for d in self.discs:
            if not d.active:
                continue
            for px, py in self.pegs:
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

        self._draw()

        if any_moving:
            self.root.after(FPS_DELAY, self._tick)
        else:
            self._end_turn()

    # ── End-of-turn rule enforcement ──────────────────────────────────
    def _end_turn(self):
        self.animating = False
        shooter = self.shot_disc
        p = shooter.player
        opp = 2 if p == 1 else 1
        status_msgs = []
        foul = False

        # ── Rule: Check if opponent disc was hit (when required) ──
        if self._had_opponent_discs:
            # Did the shot eventually cause an opponent disc to be hit?
            opponent_hit = any(
                d.was_hit for d in self.discs if d.player == opp
            )

            if not opponent_hit:
                foul = True
                status_msgs.append("FOUL: Failed to hit an opponent disc!")

                # Remove the shot disc (whether on board or sunk)
                shooter.active = False
                shooter.sunk = False

                # Remove any of the shooter's OWN discs that were disturbed
                for d in self.discs:
                    if d.player == p and d is not shooter and d.was_hit:
                        d.active = False
                        d.sunk = False
                        status_msgs.append(f"  P{p} disc also removed (disturbed)")

        # ── Rule: Free shot - no opponent discs, must reach 15 zone ──
        if not self._had_opponent_discs and not foul:
            if shooter.sunk:
                pass  # 20 is great
            elif shooter.active:
                dist = shooter.dist_from_center()
                # Disc inner edge must reach the 15 zone boundary
                disc_inner_edge = dist - DISC_RADIUS
                if disc_inner_edge > ZONE_15_RADIUS:
                    shooter.active = False
                    zone_name = "10" if dist <= ZONE_10_RADIUS else "5"
                    status_msgs.append(
                        f"Disc only reached {zone_name} zone.\n"
                        f"Must reach 15 zone when\nno opponent discs on board!")
            elif not shooter.active and not shooter.sunk:
                status_msgs.append("Shot went off the board!")

        # ── Rule: Remove discs touching the starting line ──
        for d in self.discs:
            if not d.active:
                continue
            dist = d.dist_from_center()
            if dist + DISC_RADIUS >= STARTING_LINE_RADIUS:
                d.active = False
                status_msgs.append(
                    f"P{d.player} disc removed (touching starting line)")

        # ── Rule: 20s are removed and set aside ──
        # Only process newly sunk discs (not already counted)
        newly_sunk = [d for d in self.discs if d.sunk]
        for d in newly_sunk:
            self.twenties_scored[d.player] += 1
            status_msgs.append(f"P{d.player} sinks a 20!")
            # Remove from disc list so it's not re-counted next turn
            self.discs.remove(d)

        # Update UI
        self._update_labels()

        if status_msgs:
            self.status_lbl.config(text="\n".join(status_msgs))

        # ── Check if round is over ──
        if self.discs_remaining[1] == 0 and self.discs_remaining[2] == 0:
            self._end_round()
            return

        # ── Switch player ──
        self.current_player = opp
        # If that player is out of discs, switch back
        if self.discs_remaining[self.current_player] == 0:
            self.current_player = p

        color = "#5599ff" if self.current_player == 1 else "#ff5555"
        self.turn_lbl.config(text=f"Player {self.current_player}'s Turn", fg=color)
        self.shoot_btn.config(state=tk.NORMAL)
        self._draw()

    def _update_labels(self):
        """Update all info labels."""
        self.discs_lbl.config(
            text=f"Discs left — P1: {self.discs_remaining[1]}  "
                 f"P2: {self.discs_remaining[2]}")
        self.twenties_lbl.config(
            text=f"20s this round — P1: {self.twenties_scored[1]}  "
                 f"P2: {self.twenties_scored[2]}")
        self.game_score_lbl.config(
            text=f"P1: {self.game_score[1]}    P2: {self.game_score[2]}")

    # ── End of round ──────────────────────────────────────────────────
    def _end_round(self):
        """Score the round using difference scoring."""
        scores = self._tally_round()
        diff = scores[1] - scores[2]

        if diff > 0:
            self.game_score[1] += diff
            round_msg = (f"Round {self.round_number} Over!\n"
                         f"P1: {scores[1]} pts  P2: {scores[2]} pts\n"
                         f"P1 earns {diff} points!")
        elif diff < 0:
            self.game_score[2] += abs(diff)
            round_msg = (f"Round {self.round_number} Over!\n"
                         f"P1: {scores[1]} pts  P2: {scores[2]} pts\n"
                         f"P2 earns {abs(diff)} points!")
        else:
            round_msg = (f"Round {self.round_number} Over!\n"
                         f"P1: {scores[1]} pts  P2: {scores[2]} pts\n"
                         f"Round tied! No points awarded.")

        self._update_labels()

        # Check for game winner
        if self.game_score[1] >= WINNING_SCORE or self.game_score[2] >= WINNING_SCORE:
            if self.game_score[1] >= WINNING_SCORE and self.game_score[2] >= WINNING_SCORE:
                # Both reached 100+ in same round scoring - higher wins
                if self.game_score[1] > self.game_score[2]:
                    winner = 1
                elif self.game_score[2] > self.game_score[1]:
                    winner = 2
                else:
                    winner = 0  # true tie
            elif self.game_score[1] >= WINNING_SCORE:
                winner = 1
            else:
                winner = 2

            if winner == 0:
                game_msg = (f"\n\n🎮 GAME TIED!\n"
                            f"P1: {self.game_score[1]}  P2: {self.game_score[2]}")
            else:
                game_msg = (f"\n\nPlayer {winner} WINS THE GAME!\n"
                            f"P1: {self.game_score[1]}  P2: {self.game_score[2]}")

            self.status_lbl.config(text=round_msg + game_msg)
            self.game_over = True
            self.shoot_btn.config(state=tk.DISABLED)
            self._draw()
            return

        # Start next round
        self.status_lbl.config(text=round_msg + "\n\nStarting next round...")
        self.root.after(2500, self._start_new_round)

    def _start_new_round(self):
        """Reset the board for a new round."""
        self.discs.clear()
        self.round_number += 1
        self.discs_remaining = {1: 12, 2: 12}
        self.twenties_scored = {1: 0, 2: 0}

        # Next round starter is the player to the left (clockwise) of last starter
        # In 2-player, just alternate
        self.round_starter = 2 if self.round_starter == 1 else 1
        self.current_player = self.round_starter

        self.round_lbl.config(text=f"Round {self.round_number}")
        color = "#5599ff" if self.current_player == 1 else "#ff5555"
        self.turn_lbl.config(text=f"Player {self.current_player}'s Turn", fg=color)
        self.shoot_btn.config(state=tk.NORMAL)
        self.status_lbl.config(text=f"Round {self.round_number} begins!\n"
                                    f"Player {self.current_player} shoots first.")
        self._update_labels()
        self._draw()

    # ── Full game reset ───────────────────────────────────────────────
    def _reset_game(self):
        self.discs.clear()
        self.current_player = 1
        self.round_starter = 1
        self.round_number = 1
        self.discs_remaining = {1: 12, 2: 12}
        self.twenties_scored = {1: 0, 2: 0}
        self.game_score = {1: 0, 2: 0}
        self.animating = False
        self.game_over = False
        self.game_score_lbl.config(text="P1: 0    P2: 0")
        self.round_lbl.config(text="Round 1")
        self.turn_lbl.config(text="Player 1's Turn", fg="#5599ff")
        self.discs_lbl.config(text="Discs left — P1: 12  P2: 12")
        self.twenties_lbl.config(text="20s this round — P1: 0  P2: 0")
        self.status_lbl.config(text="")
        self.shoot_btn.config(state=tk.NORMAL)
        self._draw()


if __name__ == "__main__":
    root = tk.Tk()
    CrokinoleGame(root)
    root.mainloop()
