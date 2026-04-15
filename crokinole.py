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
- Discs that cross the board edge fall into the gutter (ditch)
- Shooting from the player's quadrant arc on the starting line
"""

import tkinter as tk
from tkinter import ttk
import math
import threading

from crok_bot import CrokinoleAI, BoardState

# ── Board geometry (all in canvas pixels) ────────────────────────────
CANVAS_SIZE = 700
CENTER = CANVAS_SIZE // 2
BOARD_RADIUS = 300           # outer boundary
GUTTER_WIDTH = 25            # visual gutter around the board
STARTING_LINE_RADIUS = 280   # the starting/shooting line
ZONE_15_RADIUS = 80          # inside pegs = 15 zone outer edge
ZONE_10_RADIUS = 150         # 10 zone outer edge
ZONE_5_RADIUS = 220          # 5 zone outer edge
HOLE_RADIUS = 15             # center 20 hole
PEG_RING_RADIUS = 80         # pegs sit on the 15/10 boundary
PEG_RADIUS = 6
NUM_PEGS = 8
DISC_RADIUS = 14
FRICTION = 0.982
MIN_SPEED = 0.25
FPS_DELAY = 14               # ms between animation frames (~70 fps)
WINNING_SCORE = 100

# Quadrant arcs (in radians, standard math angles)
# Player 1 sits at the bottom → quadrant is the bottom arc
# Player 2 sits at the top   → quadrant is the top arc
# Each quadrant spans 90° (pi/2)
P1_ARC_CENTER = 3 * math.pi / 2   # 270° (bottom)
P2_ARC_CENTER = math.pi / 2       # 90°  (top)
QUADRANT_HALF = math.pi / 4       # 45° half-span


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
            a = 2 * math.pi * i / NUM_PEGS + math.pi / 8
            self.pegs.append((CENTER + PEG_RING_RADIUS * math.cos(a),
                              CENTER + PEG_RING_RADIUS * math.sin(a)))

        self.discs: list[Disc] = []
        self.current_player = 1
        self.round_starter = 1
        self.discs_remaining = {1: 12, 2: 12}
        self.twenties_scored = {1: 0, 2: 0}
        self.game_score = {1: 0, 2: 0}
        self.round_number = 1
        self.animating = False
        self.shot_disc = None
        self.game_over = False

        # AI
        self.ai = CrokinoleAI(player=2, risk_aversion=0.5, robustness_samples=16)
        self.p2_ai_enabled = False

        self._build_ui()
        self._draw()

    # ── Shooting position helpers ─────────────────────────────────────
    def _get_shoot_position(self):
        """Return (x, y) on the starting line arc for the current player."""
        pos_pct = self.pos_var.get() / 100.0  # -1.0 to 1.0
        if self.current_player == 1:
            angle = P1_ARC_CENTER + pos_pct * QUADRANT_HALF
        else:
            angle = P2_ARC_CENTER + pos_pct * QUADRANT_HALF
        sx = CENTER + STARTING_LINE_RADIUS * math.cos(angle)
        sy = CENTER + STARTING_LINE_RADIUS * math.sin(angle)
        return sx, sy, angle

    def _get_aim_angle(self):
        """Return the aim direction in radians (towards center, adjusted by angle slider)."""
        sx, sy, arc_angle = self._get_shoot_position()
        # Base direction: from shoot position toward center
        base_rad = math.atan2(CENTER - sy, CENTER - sx)
        # Add the angle offset
        angle_offset = math.radians(self.angle_var.get())
        return base_rad + angle_offset

    # ── UI ────────────────────────────────────────────────────────────
    def _build_ui(self):
        frame = tk.Frame(self.root)
        frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="#1a3d0c", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)

        # Right side: controls split into top (sliders) and power column
        right_frame = tk.Frame(frame, bg="#2b2b2b")
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)

        # Main controls column
        ctrl = tk.Frame(right_frame, width=220, padx=14, pady=10, bg="#2b2b2b")
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        # Power bar (vertical, on the far right)
        power_frame = tk.Frame(right_frame, width=60, padx=8, pady=10, bg="#2b2b2b")
        power_frame.pack(side=tk.RIGHT, fill=tk.Y)

        def label(parent, text, **kw):
            kw.setdefault("fg", "white")
            kw.setdefault("bg", "#2b2b2b")
            return tk.Label(parent, text=text, **kw)

        label(ctrl, "CROKINOLE", font=("Arial", 16, "bold")).pack(pady=(0, 6))

        # Game score
        label(ctrl, "Game Score (first to 100)", font=("Arial", 9), fg="#aaa").pack()
        self.game_score_lbl = label(ctrl, "P1: 0    P2: 0",
                                    font=("Consolas", 13, "bold"))
        self.game_score_lbl.pack()

        # Round info
        self.round_lbl = label(ctrl, "Round 1", font=("Arial", 11, "bold"),
                               fg="#ffcc44")
        self.round_lbl.pack(pady=(6, 2))

        self.turn_lbl = label(ctrl, "Player 1's Turn", font=("Arial", 12, "bold"),
                              fg="#5599ff")
        self.turn_lbl.pack(pady=4)

        self.discs_lbl = label(ctrl, "Discs left — P1: 12  P2: 12",
                               font=("Arial", 10))
        self.discs_lbl.pack()

        self.twenties_lbl = label(ctrl, "20s this round — P1: 0  P2: 0",
                                  font=("Arial", 10), fg="#ffcc44")
        self.twenties_lbl.pack(pady=(2, 0))

        # ── Position on shooting line ──
        label(ctrl, "Position on Line", font=("Arial", 11)).pack(pady=(14, 2))
        label(ctrl, "← left   0 = center   right →", font=("Arial", 8),
              fg="#aaa").pack()
        self.pos_var = tk.DoubleVar(value=0)
        ttk.Scale(ctrl, from_=-100, to=100, variable=self.pos_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.pos_disp = label(ctrl, "0", font=("Consolas", 10))
        self.pos_disp.pack()
        self.pos_var.trace_add("write", self._on_controls_changed)

        # ── Angle ──
        label(ctrl, "Angle (°)", font=("Arial", 11)).pack(pady=(10, 2))
        label(ctrl, "← left   0 = straight   right →", font=("Arial", 8),
              fg="#aaa").pack()
        self.angle_var = tk.DoubleVar(value=0)
        ttk.Scale(ctrl, from_=-80, to=80, variable=self.angle_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.angle_disp = label(ctrl, "0.0°", font=("Consolas", 10))
        self.angle_disp.pack()
        self.angle_var.trace_add("write", self._on_controls_changed)

        # ── Shoot button ──
        self.shoot_btn = tk.Button(ctrl, text="SHOOT!", font=("Arial", 14, "bold"),
                                   bg="#cc3333", fg="white", activebackground="#ff4444",
                                   width=14, height=2, command=self._shoot)
        self.shoot_btn.pack(pady=14)

        tk.Button(ctrl, text="New Game", font=("Arial", 10),
                  command=self._reset_game).pack()

        # ── AI controls ──
        ai_frame = tk.Frame(ctrl, bg="#2b2b2b")
        ai_frame.pack(pady=(8, 0))

        self.ai_suggest_btn = tk.Button(
            ai_frame, text="AI Suggest", font=("Arial", 10, "bold"),
            bg="#2266aa", fg="white", activebackground="#3388cc",
            command=self._ai_suggest)
        self.ai_suggest_btn.pack(side=tk.LEFT, padx=2)

        self.ai_toggle_var = tk.BooleanVar(value=False)
        self.ai_toggle_btn = tk.Checkbutton(
            ai_frame, text="P2 = AI", font=("Arial", 10),
            variable=self.ai_toggle_var, bg="#2b2b2b", fg="white",
            selectcolor="#444", activebackground="#2b2b2b",
            activeforeground="white", command=self._toggle_ai)
        self.ai_toggle_btn.pack(side=tk.LEFT, padx=6)

        self.status_lbl = label(ctrl, "", font=("Arial", 9), wraplength=210,
                                justify=tk.LEFT, fg="#ffdd66")
        self.status_lbl.pack(pady=8)

        # Scoring legend
        label(ctrl, "── Scoring Zones ──", font=("Arial", 9, "bold"),
              fg="#aaa").pack(pady=(4, 2))
        label(ctrl, "Center hole = 20  |  Inner = 15", font=("Arial", 8),
              fg="#aaa").pack()
        label(ctrl, "Middle = 10  |  Outer = 5", font=("Arial", 8),
              fg="#aaa").pack()

        # ── Vertical Power slider (right column) ──
        label(power_frame, "P\nO\nW\nE\nR", font=("Arial", 11, "bold")).pack(
            pady=(0, 4))
        self.power_var = tk.DoubleVar(value=50)
        # Vertical scale: top=100 (max), bottom=5 (min)
        ttk.Scale(power_frame, from_=100, to=5, variable=self.power_var,
                  orient=tk.VERTICAL, length=350).pack()
        self.power_disp = label(power_frame, "50", font=("Consolas", 11, "bold"))
        self.power_disp.pack(pady=4)
        self.power_var.trace_add("write", self._on_controls_changed)

    def _on_controls_changed(self, *_):
        self.angle_disp.config(text=f"{self.angle_var.get():.1f}°")
        self.power_disp.config(text=f"{self.power_var.get():.0f}")
        self.pos_disp.config(text=f"{self.pos_var.get():.0f}")
        if not self.animating:
            self._draw()

    # ── AI ────────────────────────────────────────────────────────────
    def _toggle_ai(self):
        self.p2_ai_enabled = self.ai_toggle_var.get()
        if self.p2_ai_enabled and self.current_player == 2 and not self.animating:
            self._ai_take_turn()

    def _ai_suggest(self):
        """Run AI analysis in a background thread and display the suggestion."""
        if self.animating or self.game_over:
            return
        self.ai_suggest_btn.config(state=tk.DISABLED)
        self.status_lbl.config(text="AI thinking...")

        board = BoardState.from_game(self)

        def _run():
            ai = CrokinoleAI(player=board.current_player,
                             risk_aversion=0.5, robustness_samples=16)
            plan = ai.choose_shot(board)
            self.root.after(0, lambda: self._apply_ai_suggestion(plan))

        threading.Thread(target=_run, daemon=True).start()

    def _apply_ai_suggestion(self, plan):
        """Apply AI suggestion to the UI controls (but don't shoot)."""
        self.pos_var.set(plan.shot.position)
        self.angle_var.set(plan.shot.angle)
        self.power_var.set(plan.shot.power)
        self.status_lbl.config(text=plan.explanation)
        self.ai_suggest_btn.config(state=tk.NORMAL)
        self._draw()

    def _ai_take_turn(self):
        """AI automatically takes its turn (for P2 AI mode)."""
        if self.animating or self.game_over:
            return
        if self.discs_remaining[self.current_player] <= 0:
            return
        self.status_lbl.config(text="AI thinking...")
        self.shoot_btn.config(state=tk.DISABLED)

        board = BoardState.from_game(self)

        def _run():
            plan = self.ai.choose_shot(board)
            self.root.after(0, lambda: self._ai_execute(plan))

        threading.Thread(target=_run, daemon=True).start()

    def _ai_execute(self, plan):
        """Apply AI shot and fire after a brief delay."""
        self.pos_var.set(plan.shot.position)
        self.angle_var.set(plan.shot.angle)
        self.power_var.set(plan.shot.power)
        self.status_lbl.config(text=plan.explanation)
        self._draw()
        # Brief delay so the human can see the AI's setup
        self.root.after(800, self._shoot)

    # ── Drawing ───────────────────────────────────────────────────────
    def _draw(self):
        c = self.canvas
        c.delete("all")

        # Outer gutter (ditch) area
        gr = BOARD_RADIUS + GUTTER_WIDTH
        c.create_oval(CENTER - gr, CENTER - gr, CENTER + gr, CENTER + gr,
                      fill="#3a2a1a", outline="#2a1a0a", width=3)

        # Board surface (outer boundary)
        c.create_oval(CENTER - BOARD_RADIUS, CENTER - BOARD_RADIUS,
                      CENTER + BOARD_RADIUS, CENTER + BOARD_RADIUS,
                      fill="#6b4226", outline="#4a2e18", width=2)

        # 5-point zone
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

        # 20-point zone (innermost)
        c.create_oval(CENTER - ZONE_15_RADIUS, CENTER - ZONE_15_RADIUS,
                      CENTER + ZONE_15_RADIUS, CENTER + ZONE_15_RADIUS,
                      fill="#116611", outline="#0a440a", width=2)

        # Center hole
        c.create_oval(CENTER - HOLE_RADIUS, CENTER - HOLE_RADIUS,
                      CENTER + HOLE_RADIUS, CENTER + HOLE_RADIUS,
                      fill="#111", outline="#888", width=2)

        # Starting line
        c.create_oval(CENTER - STARTING_LINE_RADIUS, CENTER - STARTING_LINE_RADIUS,
                      CENTER + STARTING_LINE_RADIUS, CENTER + STARTING_LINE_RADIUS,
                      outline="#ddd", width=2, dash=(4, 4))

        # Scoring zone lines
        for r in [ZONE_5_RADIUS, ZONE_10_RADIUS, ZONE_15_RADIUS]:
            c.create_oval(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                          outline="#333", width=1)

        # Quadrant dividers (show all 4 quadrant boundaries on the outer rim)
        for angle in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
            x1 = CENTER + STARTING_LINE_RADIUS * math.cos(angle)
            y1 = CENTER + STARTING_LINE_RADIUS * math.sin(angle)
            x2 = CENTER + BOARD_RADIUS * math.cos(angle)
            y2 = CENTER + BOARD_RADIUS * math.sin(angle)
            c.create_line(x1, y1, x2, y2, fill="#555", width=1)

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

        # Draw player quadrant arcs (highlighted for current player)
        for player, arc_center, color in [(1, P1_ARC_CENTER, "#5599ff"),
                                           (2, P2_ARC_CENTER, "#ff5555")]:
            active = (player == self.current_player and not self.animating
                      and not self.game_over)
            lc = color if active else "#555"
            lw = 3 if active else 1
            # Draw the quadrant arc on the starting line
            # tkinter arc uses degrees, measured from 3-o'clock, counter-clockwise
            start_deg = math.degrees(arc_center - QUADRANT_HALF)
            extent_deg = math.degrees(2 * QUADRANT_HALF)
            r = STARTING_LINE_RADIUS
            c.create_arc(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                         start=-start_deg, extent=-extent_deg,
                         style=tk.ARC, outline=lc, width=lw)
            # Player label
            lx = CENTER + (STARTING_LINE_RADIUS + 15) * math.cos(arc_center)
            ly = CENTER + (STARTING_LINE_RADIUS + 15) * math.sin(arc_center)
            c.create_text(lx, ly, text=f"P{player}", fill=lc,
                          font=("Arial", 10, "bold"))

        # Shooting position dot and aim line
        if not self.animating and not self.game_over:
            sx, sy, arc_angle = self._get_shoot_position()
            p_color = "#5599ff" if self.current_player == 1 else "#ff5555"

            # Draw disc preview at shoot position
            c.create_oval(sx - DISC_RADIUS, sy - DISC_RADIUS,
                          sx + DISC_RADIUS, sy + DISC_RADIUS,
                          outline=p_color, width=2, dash=(3, 3))

            # Aim line
            aim_rad = self._get_aim_angle()
            aim_len = 90
            ax = sx + aim_len * math.cos(aim_rad)
            ay = sy + aim_len * math.sin(aim_rad)
            c.create_line(sx, sy, ax, ay, fill="#ffff55", width=2, dash=(6, 4))

        # Discs on the board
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

        # Discs in the gutter (show them dimmed in the ditch area)
        for d in self.discs:
            if d.active or d.sunk:
                continue
            # Only show if they have a valid gutter position
            dist = d.dist_from_center()
            if dist > BOARD_RADIUS - DISC_RADIUS:
                fill = "#2a4a7a" if d.player == 1 else "#7a2a2a"
                c.create_oval(d.x - DISC_RADIUS, d.y - DISC_RADIUS,
                              d.x + DISC_RADIUS, d.y + DISC_RADIUS,
                              fill=fill, outline="#444", width=1)

    # ── Helper: opponent discs on the board ────────────────────────────
    def _opponent_discs_on_board(self, player):
        opp = 2 if player == 1 else 1
        return [d for d in self.discs if d.active and d.player == opp]

    # ── Scoring helpers ────────────────────────────────────────────────
    def _disc_zone_score(self, d: Disc) -> int:
        """Score a disc based on its position. Line-touching = lesser value."""
        if not d.active:
            return 0
        dist = d.dist_from_center()
        disc_outer = dist + DISC_RADIUS

        if disc_outer <= ZONE_15_RADIUS:
            return 15
        if dist <= ZONE_15_RADIUS:
            return 10  # touching 15 line
        if disc_outer <= ZONE_10_RADIUS:
            return 10
        if dist <= ZONE_10_RADIUS:
            return 5   # touching 10 line
        if disc_outer <= ZONE_5_RADIUS:
            return 5
        if dist <= ZONE_5_RADIUS:
            return 5
        if dist - DISC_RADIUS <= STARTING_LINE_RADIUS:
            return 5
        return 0

    def _tally_round(self):
        s = {1: 0, 2: 0}
        for d in self.discs:
            if d.active:
                s[d.player] += self._disc_zone_score(d)
        s[1] += self.twenties_scored[1] * 20
        s[2] += self.twenties_scored[2] * 20
        return s

    # ── Shooting / physics ────────────────────────────────────────────
    def _shoot(self):
        p = self.current_player
        if self.discs_remaining[p] <= 0 or self.animating or self.game_over:
            return

        sx, sy, _ = self._get_shoot_position()
        aim_rad = self._get_aim_angle()
        power = self.power_var.get()

        speed = power * 0.18
        vx = speed * math.cos(aim_rad)
        vy = speed * math.sin(aim_rad)

        disc = Disc(sx, sy, p, vx, vy)
        self.discs.append(disc)
        self.shot_disc = disc
        self.discs_remaining[p] -= 1

        self._had_opponent_discs = len(self._opponent_discs_on_board(p)) > 0

        # Reset hit tracking for this shot
        for d in self.discs:
            d.was_hit = False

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

            # Off the board – disc falls into the gutter (ditch)
            # No bouncing off the rim; discs simply fall off
            if dist_c + DISC_RADIUS > BOARD_RADIUS:
                # Place the disc visually in the gutter
                if dist_c > 0:
                    nx = (d.x - CENTER) / dist_c
                    ny = (d.y - CENTER) / dist_c
                    gutter_r = BOARD_RADIUS + GUTTER_WIDTH / 2
                    d.x = CENTER + nx * gutter_r
                    d.y = CENTER + ny * gutter_r
                d.vx = 0
                d.vy = 0
                d.active = False
                continue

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

        # ── Rule: Must hit opponent disc if any are on the board ──
        if self._had_opponent_discs:
            opponent_hit = any(
                d.was_hit for d in self.discs if d.player == opp
            )

            if not opponent_hit:
                foul = True
                status_msgs.append("FOUL: Failed to hit an opponent disc!")

                # Remove the shot disc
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
        newly_sunk = [d for d in self.discs if d.sunk]
        for d in newly_sunk:
            self.twenties_scored[d.player] += 1
            status_msgs.append(f"P{d.player} sinks a 20!")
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
        if self.discs_remaining[self.current_player] == 0:
            self.current_player = p

        color = "#5599ff" if self.current_player == 1 else "#ff5555"
        self.turn_lbl.config(text=f"Player {self.current_player}'s Turn", fg=color)
        self.shoot_btn.config(state=tk.NORMAL)
        self._draw()

        # If P2 is AI-controlled, auto-play
        if self.p2_ai_enabled and self.current_player == 2:
            self.root.after(400, self._ai_take_turn)

    def _update_labels(self):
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

        if self.game_score[1] >= WINNING_SCORE or self.game_score[2] >= WINNING_SCORE:
            if self.game_score[1] >= WINNING_SCORE and self.game_score[2] >= WINNING_SCORE:
                if self.game_score[1] > self.game_score[2]:
                    winner = 1
                elif self.game_score[2] > self.game_score[1]:
                    winner = 2
                else:
                    winner = 0
            elif self.game_score[1] >= WINNING_SCORE:
                winner = 1
            else:
                winner = 2

            if winner == 0:
                game_msg = (f"\n\nGAME TIED!\n"
                            f"P1: {self.game_score[1]}  P2: {self.game_score[2]}")
            else:
                game_msg = (f"\n\nPlayer {winner} WINS THE GAME!\n"
                            f"P1: {self.game_score[1]}  P2: {self.game_score[2]}")

            self.status_lbl.config(text=round_msg + game_msg)
            self.game_over = True
            self.shoot_btn.config(state=tk.DISABLED)
            self._draw()
            return

        self.status_lbl.config(text=round_msg + "\n\nStarting next round...")
        self.root.after(2500, self._start_new_round)

    def _start_new_round(self):
        self.discs.clear()
        self.round_number += 1
        self.discs_remaining = {1: 12, 2: 12}
        self.twenties_scored = {1: 0, 2: 0}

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

        if self.p2_ai_enabled and self.current_player == 2:
            self.root.after(400, self._ai_take_turn)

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
