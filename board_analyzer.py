"""
Crokinole Board Analyzer
Upload a photo of a real Crokinole board → detect discs → get AI shot recommendation.

Pipeline:
1. Load image, detect the board (possibly at an angle), rectify to top-down 700x700
2. Detect discs via Hough circles + HSV color classification
3. User clicks quadrant buttons on the board to assign P1/P2 shooting positions
4. AI optimizer suggests best shot, rendered on a 2D board canvas with trajectory
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import math
import threading
import cv2
import numpy as np
from PIL import Image, ImageTk

from crok_bot import CrokinoleAI, BoardState
from crok_bot.board_state import (
    DiscState, CENTER, BOARD_RADIUS, STARTING_LINE_RADIUS,
    ZONE_15_RADIUS, ZONE_10_RADIUS, ZONE_5_RADIUS,
    HOLE_RADIUS, PEG_RING_RADIUS, PEG_RADIUS, NUM_PEGS,
    DISC_RADIUS, PEGS, P1_ARC_CENTER, P2_ARC_CENTER, QUADRANT_HALF,
)
from crok_bot.shot import Shot
from crok_bot.physics_engine import simulate_shot

# ── Constants ─────────────────────────────────────────────────────────
CANVAS_SIZE = 700
GUTTER_WIDTH = 25
IMG_DISPLAY_SIZE = 500

# 4 quadrant positions (angle of arc center, label, canvas position)
QUADRANTS = [
    {"name": "Bottom", "angle": 3 * math.pi / 2},  # 270°
    {"name": "Top",    "angle": math.pi / 2},       # 90°
    {"name": "Left",   "angle": math.pi},           # 180°
    {"name": "Right",  "angle": 0.0},               # 0°
]

# Button positions on the canvas (just outside the board edge)
QUAD_BTN_RADIUS = BOARD_RADIUS + GUTTER_WIDTH + 18
QUAD_BTN_SIZE = 32  # half-size of the clickable button area


def _rotate_point(x, y, angle):
    """Rotate (x, y) around CENTER by angle radians."""
    dx, dy = x - CENTER, y - CENTER
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rx = dx * cos_a - dy * sin_a + CENTER
    ry = dx * sin_a + dy * cos_a + CENTER
    return rx, ry


# ══════════════════════════════════════════════════════════════════════
#  Image Processing
# ══════════════════════════════════════════════════════════════════════

class ImageProcessor:
    """Handles board detection, rectification, and disc detection."""

    def __init__(self):
        self.raw_image = None
        self.rectified = None
        self.board_center = None
        self.board_radius = None
        self.detected_discs = []

    def load_image(self, path: str):
        self.raw_image = cv2.imread(path)
        if self.raw_image is None:
            raise ValueError(f"Could not load image: {path}")

    def detect_and_rectify(self) -> bool:
        """
        Detect the board boundary, handle perspective (angled photos),
        and rectify to a 700x700 top-down view.
        Returns True if successful.
        """
        if self.raw_image is None:
            return False

        img = self.raw_image
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # ── Step 1: Find the board outline ──
        # Use adaptive thresholding + contour detection for robustness
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)

        # Try Hough circles first (works well for near-top-down)
        hough_found = False
        for dp, p1, p2 in [(1.2, 100, 50), (1.5, 80, 30), (2.0, 60, 20)]:
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT,
                dp=dp, minDist=min(w, h) // 3,
                param1=p1, param2=p2,
                minRadius=min(w, h) // 6,
                maxRadius=min(w, h) // 2,
            )
            if circles is not None:
                circles = np.round(circles[0]).astype(int)
                best = max(circles, key=lambda c: c[2])
                self.board_center = (int(best[0]), int(best[1]))
                self.board_radius = int(best[2])
                hough_found = True
                break

        if not hough_found:
            self.board_center = (w // 2, h // 2)
            self.board_radius = min(w, h) // 2 - 20

        cx, cy = self.board_center
        r = self.board_radius

        # ── Step 2: Check if board appears as an ellipse (camera at angle) ──
        # Use edge detection in the board rim region
        edges = cv2.Canny(blurred, 30, 100)

        # Mask: ring around the detected board boundary
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), int(r * 1.15), 255, -1)
        cv2.circle(mask, (cx, cy), int(r * 0.7), 0, -1)
        edges = cv2.bitwise_and(edges, mask)

        # Dilate to connect edge fragments
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        # Find contours and collect all edge points
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST,
                                        cv2.CHAIN_APPROX_NONE)
        if contours:
            all_pts = np.vstack(contours)
        else:
            all_pts = np.array([])

        # ── Step 3: Fit ellipse and decide if perspective warp is needed ──
        use_perspective = False
        ellipse = None

        if len(all_pts) >= 100:
            ellipse = cv2.fitEllipse(all_pts)
            (ecx, ecy), (axis_min, axis_max), angle = ellipse

            if axis_max > 0:
                ratio = axis_min / axis_max
                # If the ratio is < 0.92, the board is significantly tilted
                if ratio < 0.92:
                    use_perspective = True

        # ── Step 4: Rectify ──
        if use_perspective and ellipse is not None:
            (ecx, ecy), (axis_min, axis_max), angle = ellipse
            # Sample many points on the detected ellipse and map to a circle
            # Use 8 evenly spaced points for a robust homography
            rad = math.radians(angle)
            src_pts = []
            dst_pts = []
            for i in range(8):
                theta = i * math.pi / 4  # 0, 45, 90, ... 315 degrees

                # Point on the fitted ellipse
                ex = (axis_max / 2) * math.cos(theta)
                ey = (axis_min / 2) * math.sin(theta)
                rx = ex * math.cos(rad) - ey * math.sin(rad) + ecx
                ry = ex * math.sin(rad) + ey * math.cos(rad) + ecy
                src_pts.append([rx, ry])

                # Corresponding point on the target circle
                tx = CENTER + BOARD_RADIUS * math.cos(theta)
                ty = CENTER + BOARD_RADIUS * math.sin(theta)
                dst_pts.append([tx, ty])

            src_pts = np.float32(src_pts)
            dst_pts = np.float32(dst_pts)

            # Use findHomography for >4 points (more robust than getPerspectiveTransform)
            H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if H is not None:
                self.rectified = cv2.warpPerspective(
                    img, H, (CANVAS_SIZE, CANVAS_SIZE),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0))
            else:
                use_perspective = False

        if not use_perspective:
            # Near top-down: simple crop and scale
            half = r
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x2 = min(w, cx + half)
            y2 = min(h, cy + half)

            cropped = img[y1:y2, x1:x2]
            ch, cw = cropped.shape[:2]
            if ch == 0 or cw == 0:
                return False

            # Scale to CANVAS_SIZE with board centered
            scale = (BOARD_RADIUS * 2) / max(cw, ch)
            new_w = int(cw * scale)
            new_h = int(ch * scale)
            resized = cv2.resize(cropped, (new_w, new_h))

            # Place on CANVAS_SIZE x CANVAS_SIZE black background
            canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
            ox = (CANVAS_SIZE - new_w) // 2
            oy = (CANVAS_SIZE - new_h) // 2
            canvas[oy:oy + new_h, ox:ox + new_w] = resized
            self.rectified = canvas

        return True

    def detect_discs(self) -> list[tuple[float, float, str]]:
        """
        Detect discs on the rectified image.
        Returns list of (x, y, color_label) in game coordinates.
        """
        if self.rectified is None:
            return []

        gray = cv2.cvtColor(self.rectified, cv2.COLOR_BGR2GRAY)

        # Try multiple parameter sets for robustness
        all_circles = []
        for blur_k, dp, p1, p2, rmin, rmax in [
            (7, 1.2, 80, 30, int(DISC_RADIUS * 0.5), int(DISC_RADIUS * 2.0)),
            (5, 1.3, 60, 25, int(DISC_RADIUS * 0.4), int(DISC_RADIUS * 2.2)),
            (9, 1.5, 50, 20, int(DISC_RADIUS * 0.6), int(DISC_RADIUS * 1.8)),
        ]:
            blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 1.5)
            circles = cv2.HoughCircles(
                blurred, cv2.HOUGH_GRADIENT,
                dp=dp, minDist=DISC_RADIUS * 2,
                param1=p1, param2=p2,
                minRadius=rmin, maxRadius=rmax,
            )
            if circles is not None:
                all_circles.extend(circles[0].tolist())

        if not all_circles:
            self.detected_discs = []
            return []

        # Deduplicate circles that are very close together
        circles_arr = np.array(all_circles)
        unique = []
        used = set()
        for i, (x, y, r) in enumerate(circles_arr):
            if i in used:
                continue
            cluster = [(x, y, r)]
            for j, (x2, y2, r2) in enumerate(circles_arr):
                if j != i and j not in used:
                    if math.hypot(x - x2, y - y2) < DISC_RADIUS * 1.5:
                        cluster.append((x2, y2, r2))
                        used.add(j)
            used.add(i)
            # Average the cluster
            avg_x = sum(c[0] for c in cluster) / len(cluster)
            avg_y = sum(c[1] for c in cluster) / len(cluster)
            avg_r = sum(c[2] for c in cluster) / len(cluster)
            unique.append((int(avg_x), int(avg_y), int(avg_r)))

        hsv = cv2.cvtColor(self.rectified, cv2.COLOR_BGR2HSV)
        discs = []

        for (x, y, radius) in unique:
            dist = math.hypot(x - CENTER, y - CENTER)
            if dist > BOARD_RADIUS - DISC_RADIUS / 2:
                continue
            if dist < HOLE_RADIUS + DISC_RADIUS / 2:
                continue

            # Filter: not a peg
            is_peg = False
            for px, py in PEGS:
                if math.hypot(x - px, y - py) < PEG_RADIUS + DISC_RADIUS:
                    is_peg = True
                    break
            if is_peg:
                continue

            # Classify color
            roi_r = max(4, radius // 2)
            y1 = max(0, y - roi_r)
            y2 = min(CANVAS_SIZE, y + roi_r)
            x1 = max(0, x - roi_r)
            x2 = min(CANVAS_SIZE, x + roi_r)
            roi = hsv[y1:y2, x1:x2]
            if roi.size == 0:
                continue

            mean_h = np.mean(roi[:, :, 0])
            mean_s = np.mean(roi[:, :, 1])
            mean_v = np.mean(roi[:, :, 2])
            color_label = self._classify_color(mean_h, mean_s, mean_v)
            discs.append((float(x), float(y), color_label))

        self.detected_discs = discs
        return discs

    def _classify_color(self, h: float, s: float, v: float) -> str:
        if s < 40:
            return "dark" if v < 120 else "light"
        if h < 10 or h > 170:
            return "red"
        if 10 <= h < 25:
            return "orange"
        if 25 <= h < 35:
            return "yellow"
        if 35 <= h < 85:
            return "green"
        if 85 <= h < 130:
            return "blue"
        if 130 <= h < 170:
            return "purple"
        return "unknown"

    def get_color_labels(self) -> list[str]:
        return sorted(set(c for _, _, c in self.detected_discs))


# ══════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════

class BoardAnalyzer:
    """Main GUI application for the board analyzer."""

    def __init__(self, root):
        self.root = root
        self.root.title("Crokinole Board Analyzer")
        self.root.resizable(False, False)

        self.processor = ImageProcessor()
        self.board_state = None
        self.shot_plan = None
        self.manual_discs = []
        self.photo_tk = None
        self.player_colors = {}

        # Quadrant assignments: index → player (None, 1, or 2)
        # 0=Bottom, 1=Top, 2=Left, 3=Right
        self.quadrant_player = [None, None, None, None]
        # Which quadrant is the current shooter? (index into QUADRANTS)
        self.shooter_quadrant = None

        self._build_ui()
        self._draw_board()

    def _build_ui(self):
        # ── Top toolbar ──
        toolbar = tk.Frame(self.root, bg="#333", padx=8, pady=6)
        toolbar.pack(fill=tk.X)

        tk.Button(toolbar, text="Load Image", font=("Arial", 10, "bold"),
                  command=self._load_image).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Auto Detect", font=("Arial", 10, "bold"),
                  bg="#226644", fg="white",
                  command=self._auto_detect).pack(side=tk.LEFT, padx=4)

        ttk.Separator(toolbar, orient=tk.VERTICAL).pack(
            side=tk.LEFT, padx=8, fill=tk.Y)

        tk.Button(toolbar, text="Run AI", font=("Arial", 10, "bold"),
                  bg="#2266aa", fg="white",
                  command=self._run_ai).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Reset", font=("Arial", 10),
                  command=self._reset).pack(side=tk.LEFT, padx=4)

        # ── Main content ──
        main = tk.Frame(self.root)
        main.pack(fill=tk.BOTH, expand=True)

        # Left panel: image + controls
        left = tk.Frame(main, bg="#1a1a1a", width=IMG_DISPLAY_SIZE + 20)
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)

        self.img_canvas = tk.Canvas(left, width=IMG_DISPLAY_SIZE,
                                     height=IMG_DISPLAY_SIZE,
                                     bg="#1a1a1a", highlightthickness=0)
        self.img_canvas.pack(padx=10, pady=10)
        self.img_canvas.create_text(
            IMG_DISPLAY_SIZE // 2, IMG_DISPLAY_SIZE // 2,
            text="Load an image\nof the board",
            fill="#666", font=("Arial", 14), justify=tk.CENTER)

        # Color-to-player assignment
        assign_frame = tk.LabelFrame(left, text="Color \u2192 Player",
                                      bg="#1a1a1a", fg="white",
                                      font=("Arial", 10, "bold"),
                                      padx=8, pady=6)
        assign_frame.pack(fill=tk.X, padx=10, pady=(0, 5))
        self.color_assign_frame = tk.Frame(assign_frame, bg="#1a1a1a")
        self.color_assign_frame.pack(fill=tk.X)
        self.color_widgets = {}

        # Manual disc controls
        manual_frame = tk.LabelFrame(left, text="Manual Adjust",
                                      bg="#1a1a1a", fg="white",
                                      font=("Arial", 10, "bold"),
                                      padx=8, pady=6)
        manual_frame.pack(fill=tk.X, padx=10, pady=(0, 5))
        tk.Label(manual_frame,
                 text="Left-click board: add P1 disc\n"
                      "Right-click board: add P2 disc\n"
                      "Middle-click disc: remove it",
                 bg="#1a1a1a", fg="#aaa", font=("Arial", 9),
                 justify=tk.LEFT).pack()
        tk.Button(manual_frame, text="Clear Manual Discs", font=("Arial", 9),
                  command=self._clear_manual).pack(pady=(4, 0))

        # Instructions
        tk.Label(left,
                 text="Click the quadrant buttons on\n"
                      "the board to assign players.\n"
                      "Click again to change/clear.",
                 bg="#1a1a1a", fg="#888", font=("Arial", 9),
                 justify=tk.CENTER).pack(pady=8)

        # Right panel: board canvas + status
        right = tk.Frame(main, bg="#2b2b2b")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.board_canvas = tk.Canvas(right, width=CANVAS_SIZE,
                                       height=CANVAS_SIZE,
                                       bg="#1a3d0c", highlightthickness=0)
        self.board_canvas.pack(padx=10, pady=(10, 5))
        self.board_canvas.bind("<Button-1>", self._on_board_click)
        self.board_canvas.bind("<Button-3>", self._on_board_right_click)
        self.board_canvas.bind("<Button-2>", self._on_board_middle_click)

        # Status
        self.status_text = tk.Text(right, height=8, width=80,
                                    bg="#222", fg="#ffdd66",
                                    font=("Consolas", 10),
                                    wrap=tk.WORD, state=tk.DISABLED)
        self.status_text.pack(padx=10, pady=(0, 10), fill=tk.X)

    # ── Status ────────────────────────────────────────────────────────
    def _set_status(self, text: str):
        self.status_text.config(state=tk.NORMAL)
        self.status_text.delete("1.0", tk.END)
        self.status_text.insert("1.0", text)
        self.status_text.config(state=tk.DISABLED)

    # ── Image loading ─────────────────────────────────────────────────
    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Select Crokinole Board Photo",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"),
                       ("All files", "*.*")])
        if not path:
            return
        try:
            self.processor.load_image(path)
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        self._show_image(self.processor.raw_image, "Raw image loaded")
        self._set_status(f"Image loaded: {path}\n"
                         "Click 'Auto Detect' to find the board and discs.")

    def _show_image(self, img_bgr, title=""):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = IMG_DISPLAY_SIZE / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(rgb, (new_w, new_h))
        pil_img = Image.fromarray(resized)
        self.photo_tk = ImageTk.PhotoImage(pil_img)
        self.img_canvas.delete("all")
        self.img_canvas.create_image(
            IMG_DISPLAY_SIZE // 2, IMG_DISPLAY_SIZE // 2,
            image=self.photo_tk, anchor=tk.CENTER)
        if title:
            self.img_canvas.create_text(
                IMG_DISPLAY_SIZE // 2, 20,
                text=title, fill="white", font=("Arial", 10, "bold"))

    # ── Auto detect (board + discs in one click) ──────────────────────
    def _auto_detect(self):
        if self.processor.raw_image is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        self._set_status("Detecting board and rectifying...")

        ok = self.processor.detect_and_rectify()
        if not ok or self.processor.rectified is None:
            self._set_status("Could not detect the board.\n"
                             "Try a clearer photo.")
            return

        # Show rectified image
        self._show_image(self.processor.rectified, "Rectified (top-down)")

        # Detect discs
        discs = self.processor.detect_discs()

        # Show discs on rectified
        vis = self.processor.rectified.copy()
        for x, y, color in discs:
            bgr = self._color_label_to_bgr(color)
            cv2.circle(vis, (int(x), int(y)), DISC_RADIUS, bgr, 2)
            cv2.putText(vis, color[:3], (int(x) - 10, int(y) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        self._show_image(vis, f"Detected {len(discs)} disc(s)")

        self._build_color_assignment()
        self._draw_board()

        colors = self.processor.get_color_labels()
        self._set_status(
            f"Board rectified. Detected {len(discs)} disc(s).\n"
            f"Colors: {', '.join(colors) if colors else 'none'}\n\n"
            "1. Assign colors to players (left panel)\n"
            "2. Click quadrant buttons on the board to set\n"
            "   who shoots from where (cycles: - \u2192 P1 \u2192 P2 \u2192 -)\n"
            "3. Click 'Run AI' for a recommendation")

    def _color_label_to_bgr(self, label):
        return {"dark": (50, 50, 50), "light": (200, 200, 180),
                "red": (0, 0, 220), "orange": (0, 140, 255),
                "yellow": (0, 230, 255), "green": (0, 180, 0),
                "blue": (220, 100, 0), "purple": (180, 0, 180),
                "unknown": (128, 128, 128)}.get(label, (128, 128, 128))

    def _color_label_to_hex(self, label):
        return {"dark": "#333333", "light": "#ccccaa",
                "red": "#dd3333", "orange": "#ff8800",
                "yellow": "#eecc00", "green": "#33aa33",
                "blue": "#3366cc", "purple": "#9933cc",
                "unknown": "#888888"}.get(label, "#888888")

    # ── Color assignment UI ───────────────────────────────────────────
    def _build_color_assignment(self):
        for w in self.color_assign_frame.winfo_children():
            w.destroy()
        self.color_widgets.clear()

        colors = self.processor.get_color_labels()
        if not colors:
            tk.Label(self.color_assign_frame, text="No colors detected",
                     bg="#1a1a1a", fg="#888").pack()
            return

        for color in colors:
            row = tk.Frame(self.color_assign_frame, bg="#1a1a1a")
            row.pack(fill=tk.X, pady=2)

            swatch = tk.Label(row, text=f"  {color}  ",
                              bg=self._color_label_to_hex(color),
                              fg="white", font=("Arial", 9, "bold"))
            swatch.pack(side=tk.LEFT, padx=4)

            var = tk.StringVar(value="P1" if len(self.color_widgets) == 0 else "P2")
            combo = ttk.Combobox(row, textvariable=var,
                                 values=["P1", "P2", "Ignore"],
                                 width=6, state="readonly")
            combo.pack(side=tk.LEFT, padx=4)
            self.color_widgets[color] = var

            count = sum(1 for _, _, c in self.processor.detected_discs if c == color)
            tk.Label(row, text=f"({count})",
                     bg="#1a1a1a", fg="#aaa", font=("Arial", 9)).pack(side=tk.LEFT)

    # ── Board click handling ──────────────────────────────────────────
    def _on_board_click(self, event):
        """Left click: check if a quadrant button was clicked, else add P1 disc."""
        x, y = event.x, event.y

        # Check quadrant buttons first
        for i, q in enumerate(QUADRANTS):
            bx = CENTER + QUAD_BTN_RADIUS * math.cos(q["angle"])
            by = CENTER + QUAD_BTN_RADIUS * math.sin(q["angle"])
            if abs(x - bx) < QUAD_BTN_SIZE and abs(y - by) < QUAD_BTN_SIZE:
                self._cycle_quadrant(i)
                return

        # Otherwise add P1 disc
        dist = math.hypot(x - CENTER, y - CENTER)
        if HOLE_RADIUS < dist < BOARD_RADIUS:
            self.manual_discs.append((x, y, 1))
            self._draw_board()

    def _on_board_right_click(self, event):
        x, y = event.x, event.y
        dist = math.hypot(x - CENTER, y - CENTER)
        if HOLE_RADIUS < dist < BOARD_RADIUS:
            self.manual_discs.append((x, y, 2))
            self._draw_board()

    def _on_board_middle_click(self, event):
        x, y = event.x, event.y
        best_idx = None
        best_dist = DISC_RADIUS * 2
        for i, (dx, dy, _) in enumerate(self.manual_discs):
            d = math.hypot(x - dx, y - dy)
            if d < best_dist:
                best_dist = d
                best_idx = i
        if best_idx is not None:
            self.manual_discs.pop(best_idx)
            self._draw_board()

    def _clear_manual(self):
        self.manual_discs.clear()
        self._draw_board()

    def _cycle_quadrant(self, idx):
        """Cycle a quadrant assignment: None → P1 (shooting) → P2 (shooting) → None"""
        current = self.quadrant_player[idx]
        if current is None:
            self.quadrant_player[idx] = 1
            self.shooter_quadrant = idx
        elif current == 1:
            self.quadrant_player[idx] = 2
            self.shooter_quadrant = idx
        else:
            self.quadrant_player[idx] = None
            if self.shooter_quadrant == idx:
                self.shooter_quadrant = None

        # Clear the shot plan when assignments change
        self.shot_plan = None
        self.board_state = None
        self._draw_board()

    # ── Board state construction ──────────────────────────────────────
    def _build_board_state(self) -> BoardState | None:
        """Build BoardState from detected + manual discs and quadrant assignments."""
        # Map colors to players
        self.player_colors = {}
        for color, var in self.color_widgets.items():
            val = var.get()
            if val == "P1":
                self.player_colors[color] = 1
            elif val == "P2":
                self.player_colors[color] = 2

        # Collect all discs
        discs = []
        for x, y, color in self.processor.detected_discs:
            player = self.player_colors.get(color)
            if player is not None:
                discs.append(DiscState(x=x, y=y, player=player))
        for x, y, player in self.manual_discs:
            discs.append(DiscState(x=x, y=y, player=player))

        if not discs and self.shooter_quadrant is None:
            return None

        # Determine current player from the shooter quadrant
        if self.shooter_quadrant is None:
            messagebox.showwarning("No Shooter",
                                   "Click a quadrant button on the board\n"
                                   "to set who is shooting from where.")
            return None

        current_player = self.quadrant_player[self.shooter_quadrant]
        if current_player is None:
            return None

        shooter_angle = QUADRANTS[self.shooter_quadrant]["angle"]

        # Rotate the board so the shooter's quadrant maps to the standard
        # position: P1 = bottom (270°), P2 = top (90°)
        if current_player == 1:
            target_angle = P1_ARC_CENTER  # 270° = bottom
        else:
            target_angle = P2_ARC_CENTER  # 90° = top

        rotation = target_angle - shooter_angle

        rotated_discs = []
        for d in discs:
            rx, ry = _rotate_point(d.x, d.y, rotation)
            rotated_discs.append(DiscState(x=rx, y=ry, player=d.player))

        p1_count = sum(1 for d in rotated_discs if d.player == 1)
        p2_count = sum(1 for d in rotated_discs if d.player == 2)

        return BoardState(
            discs=rotated_discs,
            current_player=current_player,
            discs_remaining={1: max(0, 12 - p1_count), 2: max(0, 12 - p2_count)},
            twenties_scored={1: 0, 2: 0},
            game_score={1: 0, 2: 0},
        )

    def _get_rotation_for_display(self) -> float:
        """Get the inverse rotation angle to map AI results back to display coords."""
        if self.shooter_quadrant is None:
            return 0.0
        current_player = self.quadrant_player[self.shooter_quadrant]
        if current_player is None:
            return 0.0
        shooter_angle = QUADRANTS[self.shooter_quadrant]["angle"]
        if current_player == 1:
            target_angle = P1_ARC_CENTER
        else:
            target_angle = P2_ARC_CENTER
        return -(target_angle - shooter_angle)  # inverse rotation

    # ── AI ────────────────────────────────────────────────────────────
    def _run_ai(self):
        board = self._build_board_state()
        if board is None:
            return

        self._set_status("AI is analyzing the board...\nThis may take a moment.")

        def _run():
            ai = CrokinoleAI(player=board.current_player,
                             risk_aversion=0.5, robustness_samples=16)
            plan = ai.choose_shot(board)
            self.root.after(0, lambda: self._show_ai_result(board, plan))

        threading.Thread(target=_run, daemon=True).start()

    def _show_ai_result(self, board, plan):
        self.shot_plan = plan
        self.board_state = board
        self._draw_board()

        p = board.current_player
        q_name = QUADRANTS[self.shooter_quadrant]["name"] if self.shooter_quadrant is not None else "?"
        self._set_status(
            f"=== AI Recommendation ===\n"
            f"Player {p} shooting from {q_name} quadrant\n\n"
            f"{plan.explanation}\n\n"
            f"Strategy: {plan.strategy_type.upper()}\n"
            f"Robust score: {plan.evaluation.robust_score:+.1f}\n"
            f"Consistency: avg={plan.evaluation.mean_score:+.1f}, "
            f"std={plan.evaluation.std_score:.1f}")

    # ── Board drawing ─────────────────────────────────────────────────
    def _draw_board(self):
        c = self.board_canvas
        c.delete("all")

        # Gutter
        gr = BOARD_RADIUS + GUTTER_WIDTH
        c.create_oval(CENTER - gr, CENTER - gr, CENTER + gr, CENTER + gr,
                      fill="#3a2a1a", outline="#2a1a0a", width=3)

        # Board surface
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

        # 15-point zone
        c.create_oval(CENTER - ZONE_10_RADIUS, CENTER - ZONE_10_RADIUS,
                      CENTER + ZONE_10_RADIUS, CENTER + ZONE_10_RADIUS,
                      fill="#c4a55a", outline="#8a7230", width=2)

        # 20-point zone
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

        # Zone lines
        for r in [ZONE_5_RADIUS, ZONE_10_RADIUS, ZONE_15_RADIUS]:
            c.create_oval(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                          outline="#333", width=1)

        # Quadrant dividers
        for angle in [0, math.pi / 2, math.pi, 3 * math.pi / 2]:
            x1 = CENTER + STARTING_LINE_RADIUS * math.cos(angle)
            y1 = CENTER + STARTING_LINE_RADIUS * math.sin(angle)
            x2 = CENTER + BOARD_RADIUS * math.cos(angle)
            y2 = CENTER + BOARD_RADIUS * math.sin(angle)
            c.create_line(x1, y1, x2, y2, fill="#555", width=1)

        # Pegs
        for px, py in PEGS:
            c.create_oval(px - PEG_RADIUS, py - PEG_RADIUS,
                          px + PEG_RADIUS, py + PEG_RADIUS,
                          fill="#c0c0c0", outline="#666", width=1)

        # Zone labels
        c.create_text(CENTER, CENTER, text="20", fill="#888", font=("Arial", 9))
        c.create_text(CENTER, CENTER - 55, text="15", fill="white",
                      font=("Arial", 10, "bold"))
        c.create_text(CENTER, CENTER - 115, text="10", fill="white",
                      font=("Arial", 10, "bold"))
        c.create_text(CENTER, CENTER - 185, text="5", fill="#333",
                      font=("Arial", 10, "bold"))

        # ── Quadrant selector buttons ──
        for i, q in enumerate(QUADRANTS):
            bx = CENTER + QUAD_BTN_RADIUS * math.cos(q["angle"])
            by = CENTER + QUAD_BTN_RADIUS * math.sin(q["angle"])

            player = self.quadrant_player[i]
            is_shooter = (i == self.shooter_quadrant)

            if player == 1:
                fill = "#2255aa"
                text = "P1"
                outline = "#5599ff" if is_shooter else "#336699"
            elif player == 2:
                fill = "#aa2222"
                text = "P2"
                outline = "#ff5555" if is_shooter else "#993333"
            else:
                fill = "#444"
                text = q["name"][:3]
                outline = "#666"

            lw = 3 if is_shooter else 1

            # Button background
            c.create_rectangle(bx - QUAD_BTN_SIZE, by - QUAD_BTN_SIZE,
                               bx + QUAD_BTN_SIZE, by + QUAD_BTN_SIZE,
                               fill=fill, outline=outline, width=lw)

            # Button text
            c.create_text(bx, by - 6, text=text,
                          fill="white", font=("Arial", 11, "bold"))
            c.create_text(bx, by + 10, text=q["name"],
                          fill="#ccc", font=("Arial", 7))

            # Shooting indicator
            if is_shooter:
                c.create_text(bx, by - QUAD_BTN_SIZE - 8,
                              text="\u25B6 SHOOTER",
                              fill="#ffcc00", font=("Arial", 8, "bold"))

                # Draw the quadrant arc highlight
                arc_angle = q["angle"]
                r = STARTING_LINE_RADIUS
                start_deg = math.degrees(arc_angle - QUADRANT_HALF)
                extent_deg = math.degrees(2 * QUADRANT_HALF)
                p_color = "#5599ff" if player == 1 else "#ff5555"
                c.create_arc(CENTER - r, CENTER - r, CENTER + r, CENTER + r,
                             start=-start_deg, extent=-extent_deg,
                             style=tk.ARC, outline=p_color, width=3)

        # ── Detected discs ──
        for x, y, color_label in self.processor.detected_discs:
            player = self.player_colors.get(color_label)
            if player is None:
                fill, outline, label_text = "#888", "#aaa", "?"
            elif player == 1:
                fill, outline, label_text = "#4488ee", "#aaccff", "1"
            else:
                fill, outline, label_text = "#ee4444", "#ffaaaa", "2"

            c.create_oval(x - DISC_RADIUS, y - DISC_RADIUS,
                          x + DISC_RADIUS, y + DISC_RADIUS,
                          fill=fill, outline=outline, width=2)
            c.create_text(x, y, text=label_text, fill="white",
                          font=("Arial", 8, "bold"))

        # ── Manual discs ──
        for x, y, player in self.manual_discs:
            fill = "#4488ee" if player == 1 else "#ee4444"
            outline = "#aaccff" if player == 1 else "#ffaaaa"
            c.create_oval(x - DISC_RADIUS, y - DISC_RADIUS,
                          x + DISC_RADIUS, y + DISC_RADIUS,
                          fill=fill, outline=outline, width=2)
            c.create_text(x, y, text=str(player), fill="white",
                          font=("Arial", 8, "bold"))
            c.create_text(x + DISC_RADIUS, y - DISC_RADIUS,
                          text="m", fill="#ffcc00", font=("Arial", 6))

        # ── AI shot overlay ──
        if self.shot_plan is not None and self.board_state is not None:
            self._draw_shot_overlay()

    def _draw_shot_overlay(self):
        """Draw the AI recommended shot, rotated back to display coordinates."""
        c = self.board_canvas
        plan = self.shot_plan
        player = self.board_state.current_player
        shot = plan.shot
        inv_rot = self._get_rotation_for_display()

        # Strategy color
        color_map = {
            "20_attempt": "#ffd700", "attack": "#ff6633",
            "combo": "#ff33ff", "place": "#33ff66", "defend": "#66ccff",
        }
        shot_color = color_map.get(plan.strategy_type, "#ffff55")

        # Get start position in AI coordinates, then rotate to display
        sx_ai, sy_ai, _ = shot.get_start_xy(player)
        sx, sy = _rotate_point(sx_ai, sy_ai, inv_rot)

        # Draw shooting position
        c.create_oval(sx - DISC_RADIUS - 3, sy - DISC_RADIUS - 3,
                      sx + DISC_RADIUS + 3, sy + DISC_RADIUS + 3,
                      outline=shot_color, width=3, dash=(4, 2))
        c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4,
                      fill=shot_color, outline="")

        # Aim arrow (rotate the aim direction)
        aim_rad_ai = shot.get_aim_rad(player)
        aim_rad = aim_rad_ai + inv_rot
        arrow_len = 40 + shot.power * 0.6
        ax = sx + arrow_len * math.cos(aim_rad)
        ay = sy + arrow_len * math.sin(aim_rad)
        c.create_line(sx, sy, ax, ay, fill=shot_color, width=3,
                      arrow=tk.LAST, arrowshape=(12, 15, 5))

        # Simulated trajectory
        try:
            vx, vy = shot.get_velocity(player)
            result = simulate_shot(self.board_state.discs, sx_ai, sy_ai,
                                   vx, vy, player, max_frames=500)
            sd = result.shot_disc

            if sd.sunk:
                end_x, end_y = CENTER, CENTER
            elif sd.active:
                end_x, end_y = _rotate_point(sd.x, sd.y, inv_rot)
            else:
                dx = sd.x - sx_ai
                dy = sd.y - sy_ai
                dist = math.hypot(dx, dy)
                if dist > 0:
                    edge_x = sx_ai + dx / dist * BOARD_RADIUS
                    edge_y = sy_ai + dy / dist * BOARD_RADIUS
                    end_x, end_y = _rotate_point(edge_x, edge_y, inv_rot)
                else:
                    end_x, end_y = sx, sy

            c.create_line(sx, sy, end_x, end_y,
                          fill=shot_color, width=1, dash=(3, 6))

            if sd.sunk:
                c.create_text(CENTER, CENTER + 25, text="SINKS 20!",
                              fill="#ffd700", font=("Arial", 10, "bold"))
            elif sd.active:
                c.create_oval(end_x - DISC_RADIUS, end_y - DISC_RADIUS,
                              end_x + DISC_RADIUS, end_y + DISC_RADIUS,
                              outline=shot_color, width=2, dash=(2, 2))
                c.create_text(end_x, end_y + DISC_RADIUS + 10,
                              text="lands here", fill=shot_color,
                              font=("Arial", 8))
        except Exception:
            pass

        # Target disc highlight (rotated back to display)
        if plan.target_disc is not None:
            td = plan.target_disc
            tdx, tdy = _rotate_point(td.x, td.y, inv_rot)
            c.create_oval(tdx - DISC_RADIUS - 5, tdy - DISC_RADIUS - 5,
                          tdx + DISC_RADIUS + 5, tdy + DISC_RADIUS + 5,
                          outline="#ff0000", width=2, dash=(4, 2))
            c.create_text(tdx, tdy - DISC_RADIUS - 10,
                          text="TARGET", fill="#ff4444",
                          font=("Arial", 8, "bold"))

        # Strategy label
        q_name = QUADRANTS[self.shooter_quadrant]["name"] if self.shooter_quadrant is not None else ""
        c.create_text(CENTER, CANVAS_SIZE - 30,
                      text=f"Strategy: {plan.strategy_type.upper()} | "
                           f"Power: {shot.power:.0f} | {q_name}",
                      fill=shot_color, font=("Arial", 11, "bold"))

    # ── Reset ─────────────────────────────────────────────────────────
    def _reset(self):
        self.processor = ImageProcessor()
        self.board_state = None
        self.shot_plan = None
        self.manual_discs.clear()
        self.player_colors.clear()
        self.quadrant_player = [None, None, None, None]
        self.shooter_quadrant = None

        self.img_canvas.delete("all")
        self.img_canvas.create_text(
            IMG_DISPLAY_SIZE // 2, IMG_DISPLAY_SIZE // 2,
            text="Load an image\nof the board",
            fill="#666", font=("Arial", 14), justify=tk.CENTER)

        for w in self.color_assign_frame.winfo_children():
            w.destroy()
        self.color_widgets.clear()

        self._draw_board()
        self._set_status("Reset. Load a new image to begin.")


if __name__ == "__main__":
    root = tk.Tk()
    BoardAnalyzer(root)
    root.mainloop()
