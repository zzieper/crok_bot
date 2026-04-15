"""
Crokinole Board Analyzer
Upload a photo of a real Crokinole board → detect discs → get AI shot recommendation.

Pipeline:
1. Load image, detect the circular board, rectify to top-down 700x700
2. Detect discs via Hough circles + HSV color classification
3. User selects which color is which player and whose turn / shooting side
4. AI optimizer suggests best shot, rendered on a 2D board canvas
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
IMG_DISPLAY_SIZE = 500  # max dimension for the image preview panel


# ══════════════════════════════════════════════════════════════════════
#  Image Processing
# ══════════════════════════════════════════════════════════════════════

class ImageProcessor:
    """Handles board detection, rectification, and disc detection."""

    def __init__(self):
        self.raw_image = None       # original BGR image
        self.rectified = None       # 700x700 rectified BGR image
        self.board_center = None    # (cx, cy) in raw image
        self.board_radius = None    # radius in raw image pixels
        self.detected_discs = []    # list of (x, y, color_label) in game coords

    def load_image(self, path: str):
        self.raw_image = cv2.imread(path)
        if self.raw_image is None:
            raise ValueError(f"Could not load image: {path}")

    def detect_board(self) -> bool:
        """Detect the circular board boundary. Returns True if found."""
        if self.raw_image is None:
            return False

        gray = cv2.cvtColor(self.raw_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)
        h, w = gray.shape

        # Try Hough circle detection for the board
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=w // 3,
            param1=100, param2=50,
            minRadius=w // 6, maxRadius=w // 2,
        )

        if circles is not None:
            # Take the largest circle
            circles = np.round(circles[0]).astype(int)
            best = max(circles, key=lambda c: c[2])
            self.board_center = (int(best[0]), int(best[1]))
            self.board_radius = int(best[2])
            return True

        # Fallback: try with relaxed parameters
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT,
            dp=1.5, minDist=w // 4,
            param1=80, param2=30,
            minRadius=w // 8, maxRadius=int(w * 0.6),
        )
        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            best = max(circles, key=lambda c: c[2])
            self.board_center = (int(best[0]), int(best[1]))
            self.board_radius = int(best[2])
            return True

        # Last resort: use image center and half-width
        self.board_center = (w // 2, h // 2)
        self.board_radius = min(w, h) // 2 - 20
        return True

    def rectify(self):
        """Rectify the image to a 700x700 top-down view with board centered."""
        if self.raw_image is None or self.board_center is None:
            return

        cx, cy = self.board_center
        r = self.board_radius

        # Detect if the board is an ellipse (camera angle)
        gray = cv2.cvtColor(self.raw_image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 1)

        # Create a mask around the detected circle region
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), int(r * 1.1), 255, -1)
        cv2.circle(mask, (cx, cy), int(r * 0.8), 0, -1)
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.bitwise_and(edges, mask)

        # Try to fit an ellipse
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        all_points = np.vstack(contours) if contours else np.array([])

        use_perspective = False
        if len(all_points) >= 5:
            ellipse = cv2.fitEllipse(all_points)
            (ecx, ecy), (ma, MA), angle = ellipse
            # Check eccentricity - if significantly elliptical, do perspective correction
            ratio = min(ma, MA) / max(ma, MA) if max(ma, MA) > 0 else 1
            if ratio < 0.9:
                use_perspective = True
                # Use ellipse for better center/radius
                cx, cy = int(ecx), int(ecy)
                r = int(max(ma, MA) / 2)

        if use_perspective and len(all_points) >= 5:
            # Compute perspective transform from ellipse to circle
            # Sample 4 cardinal points on the ellipse
            (ecx, ecy), (ma, MA), angle = ellipse
            rad = math.radians(angle)
            src_pts = []
            for theta in [0, 90, 180, 270]:
                t = math.radians(theta)
                # Point on ellipse
                ex = (MA / 2) * math.cos(t)
                ey = (ma / 2) * math.sin(t)
                # Rotate by ellipse angle
                rx = ex * math.cos(rad) - ey * math.sin(rad) + ecx
                ry = ex * math.sin(rad) + ey * math.cos(rad) + ecy
                src_pts.append([rx, ry])

            # Target: 4 cardinal points on the output circle
            dst_pts = []
            for theta in [0, 90, 180, 270]:
                t = math.radians(theta)
                dx = CENTER + BOARD_RADIUS * math.cos(t)
                dy = CENTER + BOARD_RADIUS * math.sin(t)
                dst_pts.append([dx, dy])

            src_pts = np.float32(src_pts)
            dst_pts = np.float32(dst_pts)

            M = cv2.getPerspectiveTransform(src_pts, dst_pts)
            self.rectified = cv2.warpPerspective(
                self.raw_image, M, (CANVAS_SIZE, CANVAS_SIZE))
        else:
            # Simple crop and scale (near top-down already)
            # Crop a square around the board
            h, w = self.raw_image.shape[:2]
            x1 = max(0, cx - r)
            y1 = max(0, cy - r)
            x2 = min(w, cx + r)
            y2 = min(h, cy + r)
            cropped = self.raw_image[y1:y2, x1:x2]

            # Scale so the board fills BOARD_RADIUS in a CANVAS_SIZE image
            self.rectified = cv2.resize(cropped, (CANVAS_SIZE, CANVAS_SIZE))

    def detect_discs(self) -> list[tuple[float, float, str]]:
        """
        Detect discs on the rectified image.
        Returns list of (x, y, color_label) in game coordinates.
        """
        if self.rectified is None:
            return []

        gray = cv2.cvtColor(self.rectified, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (7, 7), 1.5)

        # Detect small circles (discs)
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT,
            dp=1.2, minDist=DISC_RADIUS * 2,
            param1=80, param2=30,
            minRadius=int(DISC_RADIUS * 0.6),
            maxRadius=int(DISC_RADIUS * 2.0),
        )

        if circles is None:
            # Try with more relaxed params
            circles = cv2.HoughCircles(
                gray, cv2.HOUGH_GRADIENT,
                dp=1.5, minDist=DISC_RADIUS * 2,
                param1=60, param2=20,
                minRadius=int(DISC_RADIUS * 0.5),
                maxRadius=int(DISC_RADIUS * 2.5),
            )

        if circles is None:
            self.detected_discs = []
            return []

        circles = np.round(circles[0]).astype(int)
        hsv = cv2.cvtColor(self.rectified, cv2.COLOR_BGR2HSV)

        discs = []
        for (x, y, radius) in circles:
            # Filter: must be on the board surface
            dist = math.hypot(x - CENTER, y - CENTER)
            if dist > BOARD_RADIUS - DISC_RADIUS / 2:
                continue  # outside or on edge
            if dist < HOLE_RADIUS + DISC_RADIUS / 2:
                continue  # in the center hole

            # Filter: not a peg
            is_peg = False
            for px, py in PEGS:
                if math.hypot(x - px, y - py) < PEG_RADIUS + DISC_RADIUS:
                    is_peg = True
                    break
            if is_peg:
                continue

            # Classify color via HSV in a small region
            roi_r = max(3, radius // 2)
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

            # Classify: use a simple heuristic
            # Most sets: dark (black/dark wood) vs light (natural/tan)
            # Or colored: red, blue, green, etc.
            color_label = self._classify_color(mean_h, mean_s, mean_v)
            discs.append((float(x), float(y), color_label))

        self.detected_discs = discs
        return discs

    def _classify_color(self, h: float, s: float, v: float) -> str:
        """Classify a disc color from HSV values."""
        # Low saturation = black, white, or gray
        if s < 40:
            return "dark" if v < 120 else "light"

        # High saturation = colored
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
        """Get the unique color labels detected."""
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
        self.manual_discs = []       # user-added discs: (x, y, player)
        self.photo_tk = None         # keep reference to prevent GC
        self.player_colors = {}      # color_label -> player (1 or 2)

        self._build_ui()
        self._draw_board()

    def _build_ui(self):
        # ── Top toolbar ──
        toolbar = tk.Frame(self.root, bg="#333", padx=8, pady=6)
        toolbar.pack(fill=tk.X)

        tk.Button(toolbar, text="Load Image", font=("Arial", 10, "bold"),
                  command=self._load_image).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Detect Board", font=("Arial", 10),
                  command=self._detect_board).pack(side=tk.LEFT, padx=4)
        tk.Button(toolbar, text="Detect Discs", font=("Arial", 10),
                  command=self._detect_discs).pack(side=tk.LEFT, padx=4)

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

        # Left: image preview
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

        # Color-to-player assignment panel
        assign_frame = tk.LabelFrame(left, text="Color → Player",
                                      bg="#1a1a1a", fg="white",
                                      font=("Arial", 10, "bold"),
                                      padx=8, pady=8)
        assign_frame.pack(fill=tk.X, padx=10, pady=(0, 5))

        self.color_assign_frame = tk.Frame(assign_frame, bg="#1a1a1a")
        self.color_assign_frame.pack(fill=tk.X)

        self.color_widgets = {}  # will be populated after disc detection

        # Turn + side selection
        turn_frame = tk.LabelFrame(left, text="Turn & Shooting Side",
                                    bg="#1a1a1a", fg="white",
                                    font=("Arial", 10, "bold"),
                                    padx=8, pady=8)
        turn_frame.pack(fill=tk.X, padx=10, pady=(0, 5))

        tf = tk.Frame(turn_frame, bg="#1a1a1a")
        tf.pack(fill=tk.X)

        tk.Label(tf, text="Turn:", bg="#1a1a1a", fg="white",
                 font=("Arial", 10)).pack(side=tk.LEFT)
        self.turn_var = tk.IntVar(value=1)
        tk.Radiobutton(tf, text="P1", variable=self.turn_var, value=1,
                       bg="#1a1a1a", fg="white", selectcolor="#444",
                       font=("Arial", 10)).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(tf, text="P2", variable=self.turn_var, value=2,
                       bg="#1a1a1a", fg="white", selectcolor="#444",
                       font=("Arial", 10)).pack(side=tk.LEFT, padx=4)

        sf = tk.Frame(turn_frame, bg="#1a1a1a")
        sf.pack(fill=tk.X, pady=(4, 0))
        tk.Label(sf, text="Shooting from:", bg="#1a1a1a", fg="white",
                 font=("Arial", 10)).pack(side=tk.LEFT)
        self.side_var = tk.StringVar(value="bottom")
        tk.Radiobutton(sf, text="Bottom", variable=self.side_var,
                       value="bottom", bg="#1a1a1a", fg="white",
                       selectcolor="#444",
                       font=("Arial", 10)).pack(side=tk.LEFT, padx=4)
        tk.Radiobutton(sf, text="Top", variable=self.side_var,
                       value="top", bg="#1a1a1a", fg="white",
                       selectcolor="#444",
                       font=("Arial", 10)).pack(side=tk.LEFT, padx=4)

        # Manual disc controls
        manual_frame = tk.LabelFrame(left, text="Manual Adjust",
                                      bg="#1a1a1a", fg="white",
                                      font=("Arial", 10, "bold"),
                                      padx=8, pady=8)
        manual_frame.pack(fill=tk.X, padx=10, pady=(0, 5))
        tk.Label(manual_frame,
                 text="Left-click board: add P1 disc\n"
                      "Right-click board: add P2 disc\n"
                      "Middle-click disc: remove it",
                 bg="#1a1a1a", fg="#aaa", font=("Arial", 9),
                 justify=tk.LEFT).pack()
        tk.Button(manual_frame, text="Clear Manual Discs", font=("Arial", 9),
                  command=self._clear_manual).pack(pady=(4, 0))

        # Right: board canvas + status
        right = tk.Frame(main, bg="#2b2b2b")
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.board_canvas = tk.Canvas(right, width=CANVAS_SIZE,
                                       height=CANVAS_SIZE,
                                       bg="#1a3d0c", highlightthickness=0)
        self.board_canvas.pack(padx=10, pady=(10, 5))

        # Click handlers for manual disc placement
        self.board_canvas.bind("<Button-1>", self._on_board_left_click)
        self.board_canvas.bind("<Button-3>", self._on_board_right_click)
        self.board_canvas.bind("<Button-2>", self._on_board_middle_click)

        # Status / AI output
        self.status_text = tk.Text(right, height=8, width=80,
                                    bg="#222", fg="#ffdd66",
                                    font=("Consolas", 10),
                                    wrap=tk.WORD, state=tk.DISABLED)
        self.status_text.pack(padx=10, pady=(0, 10), fill=tk.X)

    # ── Status helpers ────────────────────────────────────────────────
    def _set_status(self, text: str):
        self.status_text.config(state=tk.NORMAL)
        self.status_text.delete("1.0", tk.END)
        self.status_text.insert("1.0", text)
        self.status_text.config(state=tk.DISABLED)

    # ── Image loading & display ───────────────────────────────────────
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
                         "Click 'Detect Board' to find the board boundary.")

    def _show_image(self, img_bgr, title=""):
        """Display a BGR image in the image preview canvas."""
        # Convert BGR→RGB and resize to fit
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

    # ── Board detection ───────────────────────────────────────────────
    def _detect_board(self):
        if self.processor.raw_image is None:
            messagebox.showwarning("No Image", "Load an image first.")
            return

        self._set_status("Detecting board...")
        found = self.processor.detect_board()
        if not found:
            self._set_status("Could not detect board boundary.\n"
                             "Try a clearer photo with the board visible.")
            return

        # Show detected circle on the raw image
        vis = self.processor.raw_image.copy()
        cx, cy = self.processor.board_center
        r = self.processor.board_radius
        cv2.circle(vis, (cx, cy), r, (0, 255, 0), 3)
        cv2.circle(vis, (cx, cy), 5, (0, 255, 0), -1)
        self._show_image(vis, "Board detected (green circle)")

        # Rectify
        self.processor.rectify()
        if self.processor.rectified is not None:
            self._set_status(
                f"Board detected: center=({cx}, {cy}), radius={r}\n"
                f"Rectified to {CANVAS_SIZE}x{CANVAS_SIZE}.\n"
                "Click 'Detect Discs' to find discs on the board.")

    # ── Disc detection ────────────────────────────────────────────────
    def _detect_discs(self):
        if self.processor.rectified is None:
            messagebox.showwarning("No Board", "Detect the board first.")
            return

        self._set_status("Detecting discs...")
        discs = self.processor.detect_discs()

        # Show detected discs on rectified image
        vis = self.processor.rectified.copy()
        for x, y, color in discs:
            bgr = self._color_label_to_bgr(color)
            cv2.circle(vis, (int(x), int(y)), DISC_RADIUS, bgr, 2)
            cv2.putText(vis, color[:3], (int(x) - 10, int(y) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, bgr, 1)
        self._show_image(vis, f"Detected {len(discs)} disc(s)")

        # Build color assignment UI
        self._build_color_assignment()

        # Draw on board canvas
        self._draw_board()

        colors = self.processor.get_color_labels()
        self._set_status(
            f"Detected {len(discs)} disc(s).\n"
            f"Colors found: {', '.join(colors)}\n\n"
            "Assign colors to players in the left panel,\n"
            "select whose turn it is and shooting side,\n"
            "then click 'Run AI'.")

    def _color_label_to_bgr(self, label: str) -> tuple:
        """Convert color label to BGR for OpenCV drawing."""
        mapping = {
            "dark": (50, 50, 50),
            "light": (200, 200, 180),
            "red": (0, 0, 220),
            "orange": (0, 140, 255),
            "yellow": (0, 230, 255),
            "green": (0, 180, 0),
            "blue": (220, 100, 0),
            "purple": (180, 0, 180),
            "unknown": (128, 128, 128),
        }
        return mapping.get(label, (128, 128, 128))

    def _color_label_to_hex(self, label: str) -> str:
        """Convert color label to hex for tkinter."""
        mapping = {
            "dark": "#333333",
            "light": "#ccccaa",
            "red": "#dd3333",
            "orange": "#ff8800",
            "yellow": "#eecc00",
            "green": "#33aa33",
            "blue": "#3366cc",
            "purple": "#9933cc",
            "unknown": "#888888",
        }
        return mapping.get(label, "#888888")

    # ── Color-to-player assignment UI ─────────────────────────────────
    def _build_color_assignment(self):
        # Clear existing widgets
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

            # Color swatch
            swatch = tk.Label(row, text=f"  {color}  ",
                              bg=self._color_label_to_hex(color),
                              fg="white", font=("Arial", 9, "bold"))
            swatch.pack(side=tk.LEFT, padx=4)

            # Player assignment dropdown
            var = tk.StringVar(value="P1" if len(self.color_widgets) == 0 else "P2")
            combo = ttk.Combobox(row, textvariable=var,
                                 values=["P1", "P2", "Ignore"],
                                 width=6, state="readonly")
            combo.pack(side=tk.LEFT, padx=4)
            self.color_widgets[color] = var

            # Count
            count = sum(1 for _, _, c in self.processor.detected_discs if c == color)
            tk.Label(row, text=f"({count} found)",
                     bg="#1a1a1a", fg="#aaa",
                     font=("Arial", 9)).pack(side=tk.LEFT)

    # ── Manual disc placement ─────────────────────────────────────────
    def _on_board_left_click(self, event):
        """Add a P1 disc at click position."""
        x, y = event.x, event.y
        dist = math.hypot(x - CENTER, y - CENTER)
        if HOLE_RADIUS < dist < BOARD_RADIUS:
            self.manual_discs.append((x, y, 1))
            self._draw_board()

    def _on_board_right_click(self, event):
        """Add a P2 disc at click position."""
        x, y = event.x, event.y
        dist = math.hypot(x - CENTER, y - CENTER)
        if HOLE_RADIUS < dist < BOARD_RADIUS:
            self.manual_discs.append((x, y, 2))
            self._draw_board()

    def _on_board_middle_click(self, event):
        """Remove the nearest disc (manual or detected) near click."""
        x, y = event.x, event.y
        # Remove nearest manual disc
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

    # ── Board state construction ──────────────────────────────────────
    def _build_board_state(self) -> BoardState | None:
        """Build a BoardState from detected + manual discs and user selections."""
        # Map color labels to players
        self.player_colors = {}
        for color, var in self.color_widgets.items():
            val = var.get()
            if val == "P1":
                self.player_colors[color] = 1
            elif val == "P2":
                self.player_colors[color] = 2

        # Build disc list from detections
        discs = []
        for x, y, color in self.processor.detected_discs:
            player = self.player_colors.get(color)
            if player is not None:
                discs.append(DiscState(x=x, y=y, player=player))

        # Add manual discs
        for x, y, player in self.manual_discs:
            discs.append(DiscState(x=x, y=y, player=player))

        if not discs:
            return None

        current_player = self.turn_var.get()

        # Shooting side determines player mapping
        # If shooting from bottom → current player is P1 (bottom arc)
        # We need to potentially swap player numbers based on shooting side
        # Actually: the side determines which arc the current player shoots from
        # P1 always shoots from bottom arc, P2 from top
        # If user says "I'm shooting from top", and turn=P1, we need to
        # make current_player=2 internally (since P2 = top arc)
        side = self.side_var.get()
        if side == "top":
            # Swap: user's perspective is flipped
            # If they say turn=P1 and side=top, they mean the player at the top
            # In our system, top = P2. So swap.
            current_player = 2 if self.turn_var.get() == 1 else 1

        p1_count = sum(1 for d in discs if d.player == 1)
        p2_count = sum(1 for d in discs if d.player == 2)

        return BoardState(
            discs=discs,
            current_player=current_player,
            discs_remaining={1: max(0, 12 - p1_count), 2: max(0, 12 - p2_count)},
            twenties_scored={1: 0, 2: 0},
            game_score={1: 0, 2: 0},
        )

    # ── AI ────────────────────────────────────────────────────────────
    def _run_ai(self):
        board = self._build_board_state()
        if board is None:
            messagebox.showwarning("No Discs",
                                   "No discs detected or assigned.\n"
                                   "Detect discs or place them manually.")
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
        side = "bottom" if p == 1 else "top"
        self._set_status(
            f"=== AI Recommendation (Player {p}, shooting from {side}) ===\n\n"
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

        # Quadrant arc labels
        for player, arc_center, color in [(1, P1_ARC_CENTER, "#5599ff"),
                                           (2, P2_ARC_CENTER, "#ff5555")]:
            lx = CENTER + (STARTING_LINE_RADIUS + 15) * math.cos(arc_center)
            ly = CENTER + (STARTING_LINE_RADIUS + 15) * math.sin(arc_center)
            c.create_text(lx, ly, text=f"P{player}", fill=color,
                          font=("Arial", 10, "bold"))

        # ── Draw detected discs ──
        for x, y, color_label in self.processor.detected_discs:
            player = self.player_colors.get(color_label)
            if player is None:
                fill = "#888"
                outline = "#aaa"
                label_text = "?"
            elif player == 1:
                fill = "#4488ee"
                outline = "#aaccff"
                label_text = "1"
            else:
                fill = "#ee4444"
                outline = "#ffaaaa"
                label_text = "2"

            c.create_oval(x - DISC_RADIUS, y - DISC_RADIUS,
                          x + DISC_RADIUS, y + DISC_RADIUS,
                          fill=fill, outline=outline, width=2)
            c.create_text(x, y, text=label_text, fill="white",
                          font=("Arial", 8, "bold"))

        # ── Draw manual discs ──
        for x, y, player in self.manual_discs:
            fill = "#4488ee" if player == 1 else "#ee4444"
            outline = "#aaccff" if player == 1 else "#ffaaaa"
            c.create_oval(x - DISC_RADIUS, y - DISC_RADIUS,
                          x + DISC_RADIUS, y + DISC_RADIUS,
                          fill=fill, outline=outline, width=2)
            c.create_text(x, y, text=str(player), fill="white",
                          font=("Arial", 8, "bold"))
            # Small "M" marker for manual
            c.create_text(x + DISC_RADIUS, y - DISC_RADIUS,
                          text="m", fill="#ffcc00", font=("Arial", 6))

        # ── Draw AI shot overlay ──
        if self.shot_plan is not None and self.board_state is not None:
            self._draw_shot_overlay()

    def _draw_shot_overlay(self):
        """Draw the AI recommended shot on the board canvas."""
        c = self.board_canvas
        plan = self.shot_plan
        player = self.board_state.current_player
        shot = plan.shot

        # Strategy-based color
        color_map = {
            "20_attempt": "#ffd700",
            "attack": "#ff6633",
            "combo": "#ff33ff",
            "place": "#33ff66",
            "defend": "#66ccff",
        }
        shot_color = color_map.get(plan.strategy_type, "#ffff55")

        # Start position
        sx, sy, _ = shot.get_start_xy(player)

        # Draw shooting position
        c.create_oval(sx - DISC_RADIUS - 3, sy - DISC_RADIUS - 3,
                      sx + DISC_RADIUS + 3, sy + DISC_RADIUS + 3,
                      outline=shot_color, width=3, dash=(4, 2))
        c.create_oval(sx - 4, sy - 4, sx + 4, sy + 4,
                      fill=shot_color, outline="")

        # Aim direction arrow
        aim_rad = shot.get_aim_rad(player)
        arrow_len = 40 + shot.power * 0.6
        ax = sx + arrow_len * math.cos(aim_rad)
        ay = sy + arrow_len * math.sin(aim_rad)
        c.create_line(sx, sy, ax, ay, fill=shot_color, width=3,
                      arrow=tk.LAST, arrowshape=(12, 15, 5))

        # Simulated trajectory (dotted line)
        try:
            vx, vy = shot.get_velocity(player)
            board_discs = self.board_state.discs
            result = simulate_shot(board_discs, sx, sy, vx, vy, player,
                                   max_frames=500)

            # Collect trajectory points by re-simulating frame by frame
            # (We already have the result, so just draw from start to end)
            # Draw a line from start to final position of shot disc
            sd = result.shot_disc
            if sd.sunk:
                # Draw to center
                end_x, end_y = CENTER, CENTER
            elif sd.active:
                end_x, end_y = sd.x, sd.y
            else:
                # Went off board - draw toward the edge
                dx = sd.x - sx
                dy = sd.y - sy
                dist = math.hypot(dx, dy)
                if dist > 0:
                    end_x = sx + dx / dist * BOARD_RADIUS
                    end_y = sy + dy / dist * BOARD_RADIUS
                else:
                    end_x, end_y = sx, sy

            c.create_line(sx, sy, end_x, end_y,
                          fill=shot_color, width=1, dash=(3, 6))

            # Mark predicted landing
            if sd.sunk:
                c.create_text(CENTER, CENTER + 25, text="SINKS 20!",
                              fill="#ffd700", font=("Arial", 10, "bold"))
            elif sd.active:
                c.create_oval(sd.x - DISC_RADIUS, sd.y - DISC_RADIUS,
                              sd.x + DISC_RADIUS, sd.y + DISC_RADIUS,
                              outline=shot_color, width=2, dash=(2, 2))
                c.create_text(sd.x, sd.y + DISC_RADIUS + 10,
                              text="lands here", fill=shot_color,
                              font=("Arial", 8))
        except Exception:
            pass  # trajectory rendering is optional

        # Target disc highlight
        if plan.target_disc is not None:
            td = plan.target_disc
            c.create_oval(td.x - DISC_RADIUS - 5, td.y - DISC_RADIUS - 5,
                          td.x + DISC_RADIUS + 5, td.y + DISC_RADIUS + 5,
                          outline="#ff0000", width=2, dash=(4, 2))
            c.create_text(td.x, td.y - DISC_RADIUS - 10,
                          text="TARGET", fill="#ff4444",
                          font=("Arial", 8, "bold"))

        # Strategy label
        c.create_text(CENTER, CANVAS_SIZE - 30,
                      text=f"Strategy: {plan.strategy_type.upper()} | "
                           f"Power: {shot.power:.0f}",
                      fill=shot_color, font=("Arial", 11, "bold"))

    # ── Reset ─────────────────────────────────────────────────────────
    def _reset(self):
        self.processor = ImageProcessor()
        self.board_state = None
        self.shot_plan = None
        self.manual_discs.clear()
        self.player_colors.clear()

        self.img_canvas.delete("all")
        self.img_canvas.create_text(
            IMG_DISPLAY_SIZE // 2, IMG_DISPLAY_SIZE // 2,
            text="Load an image\nof the board",
            fill="#666", font=("Arial", 14), justify=tk.CENTER)

        for w in self.color_assign_frame.winfo_children():
            w.destroy()
        self.color_widgets.clear()

        self._draw_board()
        self._set_status("Reset complete. Load a new image to begin.")


# ══════════════════════════════════════════════════════════════════════
#  Entry Point
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    root = tk.Tk()
    BoardAnalyzer(root)
    root.mainloop()
