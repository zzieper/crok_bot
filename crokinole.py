"""
Crokinole Simulator
A simple 2D Python/Tkinter implementation of the board game Crokinole.
Two players alternate flicking discs. Set angle and power, then click Shoot.
"""

import tkinter as tk
from tkinter import ttk
import math

# ── Board geometry (all in canvas pixels) ────────────────────────────
CANVAS_SIZE = 700
CENTER = CANVAS_SIZE // 2
BOARD_RADIUS = 300          # outer boundary
ZONE_RADII = [300, 220, 150, 80, 30]   # 5‑pt, 10‑pt, 15‑pt, 20‑pt, hole
ZONE_SCORES = [5, 10, 15, 20]
PEG_RING_RADIUS = 80       # pegs sit on the 15/20 boundary
PEG_RADIUS = 6
NUM_PEGS = 8
DISC_RADIUS = 14
BASELINE_OFFSET = 250      # distance from center to the shooting line
FRICTION = 0.982
MIN_SPEED = 0.25
FPS_DELAY = 14              # ms between animation frames (~70 fps)


class Disc:
    """A single playing disc on the board."""
    def __init__(self, x, y, player, vx=0.0, vy=0.0):
        self.x = x
        self.y = y
        self.player = player      # 1 or 2
        self.vx = vx
        self.vy = vy
        self.active = True        # still on the board surface
        self.sunk = False         # fell into center hole

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)

    @property
    def moving(self):
        return self.active and self.speed > MIN_SPEED


class CrokinoleGame:
    """Main game class – builds UI, runs physics, tracks score."""

    def __init__(self, root):
        self.root = root
        self.root.title("Crokinole Simulator")
        self.root.resizable(False, False)

        # Peg positions (computed once)
        self.pegs = []
        for i in range(NUM_PEGS):
            a = 2 * math.pi * i / NUM_PEGS
            self.pegs.append((CENTER + PEG_RING_RADIUS * math.cos(a),
                              CENTER + PEG_RING_RADIUS * math.sin(a)))

        self.discs: list[Disc] = []
        self.current_player = 1
        self.discs_remaining = {1: 12, 2: 12}
        self.animating = False

        self._build_ui()
        self._draw()

    # ── UI ────────────────────────────────────────────────────────────
    def _build_ui(self):
        frame = tk.Frame(self.root)
        frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
                                bg="#1a3d0c", highlightthickness=0)
        self.canvas.pack(side=tk.LEFT)

        ctrl = tk.Frame(frame, width=220, padx=14, pady=14, bg="#2b2b2b")
        ctrl.pack(side=tk.RIGHT, fill=tk.Y)

        def label(text, **kw):
            return tk.Label(ctrl, text=text, fg="white", bg="#2b2b2b", **kw)

        label("CROKINOLE", font=("Arial", 16, "bold")).pack(pady=(0, 10))

        # Scores
        self.score_lbl = label("P1: 0    P2: 0", font=("Consolas", 13))
        self.score_lbl.pack()

        self.turn_lbl = label("Player 1's Turn", font=("Arial", 12, "bold"),
                              fg="#5599ff")
        self.turn_lbl.pack(pady=8)

        self.discs_lbl = label("Discs left — P1: 12  P2: 12", font=("Arial", 10))
        self.discs_lbl.pack()

        # Angle
        label("Angle (°)", font=("Arial", 11)).pack(pady=(22, 2))
        label("← left   0 = straight   right →", font=("Arial", 8),
              fg="#aaa").pack()
        self.angle_var = tk.DoubleVar(value=0)
        ttk.Scale(ctrl, from_=-80, to=80, variable=self.angle_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.angle_disp = label("0.0°", font=("Consolas", 10))
        self.angle_disp.pack()
        self.angle_var.trace_add("write", self._on_controls_changed)

        # Power
        label("Power", font=("Arial", 11)).pack(pady=(16, 2))
        self.power_var = tk.DoubleVar(value=50)
        ttk.Scale(ctrl, from_=5, to=100, variable=self.power_var,
                  orient=tk.HORIZONTAL, length=190).pack()
        self.power_disp = label("50", font=("Consolas", 10))
        self.power_disp.pack()
        self.power_var.trace_add("write", self._on_controls_changed)

        # Shoot
        self.shoot_btn = tk.Button(ctrl, text="SHOOT!", font=("Arial", 15, "bold"),
                                   bg="#cc3333", fg="white", activebackground="#ff4444",
                                   width=14, height=2, command=self._shoot)
        self.shoot_btn.pack(pady=22)

        tk.Button(ctrl, text="New Game", font=("Arial", 10),
                  command=self._reset).pack()

        self.status_lbl = label("", font=("Arial", 10), wraplength=190, justify=tk.CENTER)
        self.status_lbl.pack(pady=14)

        # Scoring legend
        label("── Scoring ──", font=("Arial", 9, "bold"), fg="#aaa").pack(pady=(10,2))
        label("Center hole  = 20 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Inner ring     = 15 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Middle ring   = 10 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Outer ring     =  5 pts", font=("Arial", 9), fg="#aaa").pack()
        label("Off the board =  0 pts", font=("Arial", 9), fg="#aaa").pack()

    def _on_controls_changed(self, *_):
        self.angle_disp.config(text=f"{self.angle_var.get():.1f}°")
        self.power_disp.config(text=f"{self.power_var.get():.0f}")
        if not self.animating:
            self._draw()

    # ── Drawing ───────────────────────────────────────────────────────
    def _draw(self):
        c = self.canvas
        c.delete("all")

        # Board zones (outside‑in)
        zone_fills = ["#c4a55a", "#991111", "#c4a55a", "#116611", "#c4a55a"]
        zone_outlines = ["#8a7230", "#660a0a", "#8a7230", "#0a440a", "#8a7230"]
        for r, fill, outline in zip(ZONE_RADII, zone_fills, zone_outlines):
            c.create_oval(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                          fill=fill, outline=outline, width=2)

        # Scoring‑zone rings (thin lines)
        for r in ZONE_RADII[1:]:
            c.create_oval(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                          outline="#333", width=1)

        # Center hole
        hr = 15
        c.create_oval(CENTER - hr, CENTER - hr, CENTER + hr, CENTER + hr,
                      fill="#111", outline="#888", width=2)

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

        # Baselines
        hw = 70  # half‑width of the baseline mark
        for player, sign, color in [(1, 1, "#5599ff"), (2, -1, "#ff5555")]:
            by = CENTER + sign * BASELINE_OFFSET
            active = (player == self.current_player and not self.animating)
            lc = color if active else "#555"
            c.create_line(CENTER - hw, by, CENTER + hw, by, fill=lc, width=3)
            c.create_text(CENTER, by + sign * 16, text=f"P{player}",
                          fill=lc, font=("Arial", 10, "bold"))

        # Aim line
        if not self.animating:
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

    # ── Shooting / physics ────────────────────────────────────────────
    def _shoot(self):
        p = self.current_player
        if self.discs_remaining[p] <= 0 or self.animating:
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
        self.discs_remaining[p] -= 1

        self.animating = True
        self.shoot_btn.config(state=tk.DISABLED)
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

            # Center hole – disc falls in
            dist_c = math.hypot(d.x - CENTER, d.y - CENTER)
            if dist_c < 14:
                d.active = False
                d.sunk = True
                continue

            # Off the board
            if dist_c + DISC_RADIUS > BOARD_RADIUS:
                d.active = False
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

        # Disc‑disc collisions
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
                        any_moving = True
                    overlap = min_dist - dist
                    a.x -= nx * overlap / 2
                    a.y -= ny * overlap / 2
                    b.x += nx * overlap / 2
                    b.y += ny * overlap / 2

        # Disc‑peg collisions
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

    # ── Turn / score logic ────────────────────────────────────────────
    def _disc_score(self, d: Disc) -> int:
        if d.sunk:
            return 20
        if not d.active:
            return 0
        dist = math.hypot(d.x - CENTER, d.y - CENTER)
        if dist < 30:
            return 20
        if dist < 80:
            return 15
        if dist < 150:
            return 10
        if dist < 220:
            return 5
        return 0

    def _tally(self):
        s = {1: 0, 2: 0}
        for d in self.discs:
            s[d.player] += self._disc_score(d)
        return s

    def _end_turn(self):
        self.animating = False

        scores = self._tally()
        self.score_lbl.config(text=f"P1: {scores[1]}    P2: {scores[2]}")
        self.discs_lbl.config(
            text=f"Discs left — P1: {self.discs_remaining[1]}  "
                 f"P2: {self.discs_remaining[2]}")

        # Game over?
        if self.discs_remaining[1] == 0 and self.discs_remaining[2] == 0:
            diff = scores[1] - scores[2]
            if diff > 0:
                msg = f"Player 1 wins!\n{scores[1]} – {scores[2]}"
            elif diff < 0:
                msg = f"Player 2 wins!\n{scores[1]} – {scores[2]}"
            else:
                msg = f"It's a tie!\n{scores[1]} – {scores[2]}"
            self.status_lbl.config(text=f"Game Over!\n{msg}")
            self.shoot_btn.config(state=tk.DISABLED)
            self._draw()
            return

        # Switch player
        self.current_player = 2 if self.current_player == 1 else 1
        # If that player is out of discs, switch back
        if self.discs_remaining[self.current_player] == 0:
            self.current_player = 2 if self.current_player == 1 else 1

        color = "#5599ff" if self.current_player == 1 else "#ff5555"
        self.turn_lbl.config(text=f"Player {self.current_player}'s Turn", fg=color)
        self.shoot_btn.config(state=tk.NORMAL)
        self._draw()

    def _reset(self):
        self.discs.clear()
        self.current_player = 1
        self.discs_remaining = {1: 12, 2: 12}
        self.animating = False
        self.score_lbl.config(text="P1: 0    P2: 0")
        self.turn_lbl.config(text="Player 1's Turn", fg="#5599ff")
        self.discs_lbl.config(text="Discs left — P1: 12  P2: 12")
        self.status_lbl.config(text="")
        self.shoot_btn.config(state=tk.NORMAL)
        self._draw()


if __name__ == "__main__":
    root = tk.Tk()
    CrokinoleGame(root)
    root.mainloop()
