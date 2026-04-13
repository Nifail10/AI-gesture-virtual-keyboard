"""
Virtual Keyboard System - Enhanced Edition
============================================
Features:
  - Dual hand tracking (Left = Mouse, Right = Keyboard)
  - Modern glassmorphism keyboard UI with neon glow effects
  - Animated key presses with ripple and scale effects
  - Live typed text display with blinking cursor
  - Color-coded hand tracking visualization
  - FPS counter and hand detection status indicators
  - Pinch distance confidence meter
  - Caps Lock toggle, Backspace support
  - Startup fade-in animation
"""

import cv2
import mediapipe as mp
import math
import numpy as np
from pynput.keyboard import Controller, Key
from pynput.mouse import Controller as MouseController, Button as MouseButton
import time
from collections import deque
try:
    import winsound          # Windows built-in — no install needed
    _SOUND_AVAILABLE = True
except ImportError:
    _SOUND_AVAILABLE = False  # Silently skip on non-Windows

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

COLORS = {
    # BGR format for OpenCV
    'bg_dark':            (35, 20, 20),
    'key_base':           (80, 71, 45),       # Dark navy-blue
    'key_hover':          (160, 140, 80),      # Brighter on hover
    'key_click':          (136, 210, 80),      # Green-cyan on click
    'cyan_neon':          (255, 217, 0),       # Neon cyan  #00D9FF
    'green_neon':         (136, 255, 0),       # Neon green #00FF88
    'orange_hand':        (0, 140, 255),       # Orange for left hand #FF8C00
    'cyan_hand':          (255, 217, 0),       # Cyan for right hand  #00D9FF
    'text_white':         (255, 255, 255),
    'text_shadow':        (80,  80,  80),
    'red':                (50,  50,  200),
    'yellow':             (30, 200, 200),
    'green':              (50, 200, 50),
    'purple':             (180, 60, 120),
}

KEYBOARD_CONFIG = {
    'key_size':      [50, 50],
    'key_spacing':   60,
    'corner_radius': 8,
    'key_alpha':     0.75,   # Base key transparency
}

# Keyboard layout rows
KEY_ROWS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", ";"],
    ["Z", "X", "C", "V", "B", "N", "M", ",", ".", "/"],
]

# ═══════════════════════════════════════════════════════════════
# EASING FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def ease_out_cubic(t: float) -> float:
    """Ease-out cubic: decelerates to a stop."""
    return 1 - pow(1 - min(t, 1.0), 3)

def ease_in_out_quad(t: float) -> float:
    """Ease-in-out quadratic: smooth acceleration and deceleration."""
    t = min(t, 1.0)
    return 2 * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 2) / 2

def ease_out_back(t: float) -> float:
    """Ease-out back: overshoots slightly then settles."""
    t = min(t, 1.0)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * pow(t - 1, 3) + c1 * pow(t - 1, 2)

# ═══════════════════════════════════════════════════════════════
# KEY ANIMATION
# ═══════════════════════════════════════════════════════════════

class KeyAnimation:
    """Tracks a single key-press animation (scale + ripple + glow)."""
    def __init__(self, button, start_frame: int):
        self.button = button
        self.start_frame = start_frame
        self.duration = 22         # frames for full animation cycle
        self.ripple_duration = 18  # frames for ripple expansion

    def get_progress(self, current_frame: float) -> float:
        """Returns normalised progress [0, 1+]."""
        return (current_frame - self.start_frame) / self.duration

    def get_scale(self, current_frame: float) -> float:
        """Returns scale factor: 1.0 → 1.15 → 1.0 with ease-out-back."""
        p = self.get_progress(current_frame)
        if p >= 1.0:
            return 1.0
        # Peak at mid-point then return
        if p < 0.5:
            return 1.0 + 0.15 * ease_out_back(p * 2)
        else:
            return 1.0 + 0.15 * (1 - ease_out_cubic((p - 0.5) * 2))

    def get_ripple_radius(self, current_frame: float):
        """Returns (radius, alpha) for ripple circle, or None if done."""
        p = (current_frame - self.start_frame) / self.ripple_duration
        if p >= 1.0:
            return None
        bw, bh = self.button.size
        max_r = int(math.hypot(bw, bh) * 0.9)
        radius = int(ease_out_cubic(p) * max_r)
        alpha = int(200 * (1 - p))
        return radius, alpha

    def is_done(self, current_frame: float) -> bool:
        return self.get_progress(current_frame) >= 1.0

# ═══════════════════════════════════════════════════════════════
# BUTTON CLASS
# ═══════════════════════════════════════════════════════════════

class Button:
    """Represents a single keyboard key."""
    def __init__(self, pos, text, size=None):
        self.pos  = pos
        self.text = text
        self.size = size if size else list(KEYBOARD_CONFIG['key_size'])
        # Per-button smooth hover state [0.0, 1.0]
        self.hover_alpha = 0.0

# ═══════════════════════════════════════════════════════════════
# DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════

def draw_rounded_rect(img, pt1, pt2, color, radius: int = 8,
                      thickness: int = -1, alpha: float = 1.0):
    """
    Draws a filled or outlined rounded rectangle using alpha blending.
    thickness=-1 means filled.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    # Clamp to image bounds
    h_img, w_img = img.shape[:2]
    x1c, y1c = max(x1, 0), max(y1, 0)
    x2c, y2c = min(x2, w_img - 1), min(y2, h_img - 1)
    if x2c <= x1c or y2c <= y1c:
        return

    if alpha < 1.0:
        overlay = img.copy()
    else:
        overlay = img

    r = min(radius, (x2 - x1) // 2, (y2 - y1) // 2)

    if thickness == -1:  # filled
        # Fill centre strips
        cv2.rectangle(overlay, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(overlay, (x1, y1 + r), (x2, y2 - r), color, -1)
        # Corner circles
        cv2.circle(overlay, (x1 + r, y1 + r), r, color, -1)
        cv2.circle(overlay, (x2 - r, y1 + r), r, color, -1)
        cv2.circle(overlay, (x1 + r, y2 - r), r, color, -1)
        cv2.circle(overlay, (x2 - r, y2 - r), r, color, -1)
    else:  # outline
        cv2.line(overlay, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(overlay, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(overlay, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(overlay, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(overlay, (x1 + r, y1 + r), (r, r), 180, 0,  90,  color, thickness)
        cv2.ellipse(overlay, (x2 - r, y1 + r), (r, r), 270, 0,  90,  color, thickness)
        cv2.ellipse(overlay, (x1 + r, y2 - r), (r, r),  90, 0,  90,  color, thickness)
        cv2.ellipse(overlay, (x2 - r, y2 - r), (r, r),   0, 0,  90,  color, thickness)

    if alpha < 1.0:
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_gradient_rect(img, pt1, pt2, color_top, color_bot, alpha: float = 1.0):
    """
    Draws a vertically-gradient filled rectangle.
    Colors are BGR tuples.
    """
    x1, y1 = pt1
    x2, y2 = pt2
    h_img, w_img = img.shape[:2]
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w_img), min(y2, h_img)
    if x2 <= x1 or y2 <= y1:
        return

    h = y2 - y1
    w = x2 - x1
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    for row in range(h):
        t = row / max(h - 1, 1)
        b = tuple(int(color_top[c] * (1 - t) + color_bot[c] * t) for c in range(3))
        grad[row] = b

    if alpha < 1.0:
        roi = img[y1:y2, x1:x2]
        blended = cv2.addWeighted(roi, 1 - alpha, grad, alpha, 0)
        img[y1:y2, x1:x2] = blended
    else:
        img[y1:y2, x1:x2] = grad


def draw_glassmorphism_box(img, x, y, w, h,
                            blur_amount: int = 25, alpha: float = 0.55,
                            border_color=None, radius: int = 12):
    """
    Draws a glassmorphism-style blurred, semi-transparent panel.
    """
    img_h, img_w = img.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, img_w), min(y + h, img_h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    blurred = cv2.GaussianBlur(roi, (blur_amount | 1, blur_amount | 1), 0)

    # Dark overlay
    dark = np.full(blurred.shape, (20, 14, 14), dtype=np.uint8)
    glass = cv2.addWeighted(blurred, 1 - alpha, dark, alpha, 0)
    img[y1:y2, x1:x2] = glass

    # Border glow
    if border_color:
        draw_rounded_rect(img, (x1, y1), (x2, y2), border_color,
                          radius=radius, thickness=2)


def draw_text_with_shadow(img, text, pos, font, scale, color,
                           shadow_color=(60, 60, 60), thickness=2):
    """Renders text with a drop-shadow for depth."""
    sx, sy = pos[0] + 2, pos[1] + 2
    cv2.putText(img, text, (sx, sy), font, scale, shadow_color, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color, thickness, cv2.LINE_AA)


def draw_glow_circle(img, center, radius, color, intensity: float = 0.7):
    """Draws a soft glowing circle using Gaussian-blurred overlay."""
    h_img, w_img = img.shape[:2]
    x, y = center
    x1 = max(x - radius * 3, 0)
    y1 = max(y - radius * 3, 0)
    x2 = min(x + radius * 3, w_img)
    y2 = min(y + radius * 3, h_img)
    if x2 <= x1 or y2 <= y1:
        return
    glow_layer = np.zeros((y2 - y1, x2 - x1, 3), dtype=np.uint8)
    cx, cy = x - x1, y - y1
    cv2.circle(glow_layer, (cx, cy), radius, color, -1)
    glow_layer = cv2.GaussianBlur(glow_layer, (0, 0), radius * 0.7)
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1.0, glow_layer, intensity, 0)


def play_key_sound(is_space: bool = False):
    """
    Play a short, subtle click sound on key press (Windows only).
    Uses winsound.Beep — no external library needed.
    Space key gets a slightly lower pitch.
    Falls back silently on non-Windows.
    """
    if not _SOUND_AVAILABLE:
        return
    try:
        freq = 600 if is_space else 900   # Hz
        winsound.Beep(freq, 40)           # 40 ms — very snappy
    except Exception:
        pass   # Never crash the main loop due to audio


# ═══════════════════════════════════════════════════════════════
# KEY RENDERING
# ═══════════════════════════════════════════════════════════════

def render_key(img, button: Button, state: str = 'normal',
               animation_scale: float = 1.0):
    """
    Renders a single keyboard key with gradient fill, rounded corners,
    neon border, and text. State: 'normal' | 'hover' | 'click'.
    """
    bx, by = button.pos
    bw, bh = button.size
    radius = KEYBOARD_CONFIG['corner_radius']

    # Apply scale for animation (scale from centre)
    if animation_scale != 1.0:
        cx, cy = bx + bw // 2, by + bh // 2
        new_w = int(bw * animation_scale)
        new_h = int(bh * animation_scale)
        bx = cx - new_w // 2
        by = cy - new_h // 2
        bw, bh = new_w, new_h

    # Choose gradient colors by state
    if state == 'click':
        top_col = (30, 130, 50)
        bot_col = (20,  90, 35)
        border_col = COLORS['green_neon']
        border_thickness = 2
    elif state == 'hover':
        t = button.hover_alpha
        top_col = tuple(int(45 * (1-t) + 60 * t) for _ in range(3))
        top_col = (int(45*(1-t)+80*t), int(50*(1-t)+100*t), int(80*(1-t)+120*t))
        bot_col = (int(30*(1-t)+60*t), int(35*(1-t)+80*t), int(60*(1-t)+100*t))
        border_col = COLORS['cyan_neon']
        border_thickness = 2
    else:
        top_col = (80, 71, 45)
        bot_col = (55, 50, 32)
        border_col = (140, 120, 70)
        border_thickness = 1

    # Draw gradient fill
    draw_gradient_rect(img, (bx, by), (bx + bw, by + bh),
                       top_col, bot_col, alpha=0.82)

    # Rounded border (outer glow simulation: slightly larger with glow color)
    if state in ('hover', 'click'):
        draw_rounded_rect(img, (bx - 1, by - 1), (bx + bw + 1, by + bh + 1),
                          border_col, radius=radius + 1, thickness=1, alpha=0.4)

    draw_rounded_rect(img, (bx, by), (bx + bw, by + bh),
                      border_col, radius=radius, thickness=border_thickness)

    # Key label
    if button.text == "Space":
        text_x = bx + bw // 2 - 30
        text_y = by + bh // 2 + 8
        draw_text_with_shadow(img, "SPACE", (text_x, text_y),
                              cv2.FONT_HERSHEY_DUPLEX, 0.7,
                              COLORS['text_white'], COLORS['text_shadow'], 1)
    elif button.text in ("←", "CAPS"):
        text_x = bx + bw // 2 - len(button.text) * 7
        text_y = by + bh // 2 + 7
        draw_text_with_shadow(img, button.text, (text_x, text_y),
                              cv2.FONT_HERSHEY_DUPLEX, 0.65,
                              COLORS['text_white'], COLORS['text_shadow'], 1)
    else:
        text_x = bx + bw // 2 - 8
        text_y = by + bh // 2 + 9
        draw_text_with_shadow(img, button.text, (text_x, text_y),
                              cv2.FONT_HERSHEY_DUPLEX, 0.75,
                              COLORS['text_white'], COLORS['text_shadow'], 2)


def render_keyboard(img, button_list, hovered_button, active_animations,
                    frame_count, is_kb_pinching, clicked_button, caps_lock):
    """
    Renders the entire keyboard panel: background panel → keys → animations.
    """
    # ------ Keyboard background panel ------
    draw_glassmorphism_box(img,
                            kb_x, kb_y, kb_w, kb_h + 30,
                            blur_amount=31, alpha=0.72,
                            border_color=COLORS['cyan_neon'],
                            radius=14)

    # Title bar label
    title = "VIRTUAL KEYBOARD"
    title_x = kb_x + kb_w // 2 - len(title) * 6
    draw_text_with_shadow(img, title, (title_x, kb_y - 12),
                          cv2.FONT_HERSHEY_DUPLEX, 0.6,
                          COLORS['cyan_neon'], (0, 0, 0), 1)

    # CAPS indicator
    if caps_lock:
        cl_x = kb_x + kb_w - 90
        draw_glassmorphism_box(img, cl_x, kb_y - 22, 80, 18,
                                blur_amount=9, alpha=0.6, radius=5)
        cv2.putText(img, "CAPS ON", (cl_x + 4, kb_y - 8),
                    cv2.FONT_HERSHEY_PLAIN, 0.9, COLORS['green_neon'], 1, cv2.LINE_AA)

    # ------ Draw each key ------
    # Build a map of buttons that have an active click animation
    animated_buttons = {}
    for anim in active_animations:
        scale = anim.get_scale(frame_count)
        animated_buttons[id(anim.button)] = scale

    for button in button_list:
        is_hovered = (button == hovered_button)
        is_clicked = (button == clicked_button)

        # Animate hover_alpha
        target_alpha = 1.0 if is_hovered else 0.0
        button.hover_alpha += (target_alpha - button.hover_alpha) * 0.2
        button.hover_alpha = max(0.0, min(1.0, button.hover_alpha))

        if is_clicked or id(button) in animated_buttons:
            state = 'click'
        elif is_hovered:
            state = 'hover'
        else:
            state = 'normal'

        scale = animated_buttons.get(id(button), 1.0)
        render_key(img, button, state=state, animation_scale=scale)

    # ------ Ripple effects from active animations ------
    for anim in active_animations:
        ripple = anim.get_ripple_radius(frame_count)
        if ripple:
            r, a_val = ripple
            bx, by = anim.button.pos
            bw, bh = anim.button.size
            cx, cy = bx + bw // 2, by + bh // 2
            # Draw semi-transparent circle
            overlay = img.copy()
            color = COLORS['cyan_neon'] if anim.button.text != "Space" else COLORS['green_neon']
            cv2.circle(overlay, (cx, cy), r, color, 2)
            img[:] = cv2.addWeighted(img, 1.0, overlay, a_val / 255.0, 0)


# ═══════════════════════════════════════════════════════════════
# HAND TRACKING VISUALIZATION
# ═══════════════════════════════════════════════════════════════

def render_hand_tracking(img, hand_lms, label, color, img_shape,
                           pinch_dist, is_pinching):
    """
    Draws hand landmarks, connections, pinch indicators, and a hand label badge.
    color: BGR tuple matching left (orange) or right (cyan) hand scheme.
    """
    h, w = img_shape[:2]

    # Custom-colored connections (thicker, colored)
    connections = mp.solutions.hands.HAND_CONNECTIONS
    for conn in connections:
        p1 = hand_lms.landmark[conn[0]]
        p2 = hand_lms.landmark[conn[1]]
        x1_, y1_ = int(p1.x * w), int(p1.y * h)
        x2_, y2_ = int(p2.x * w), int(p2.y * h)
        cv2.line(img, (x1_, y1_), (x2_, y2_), color, 3, cv2.LINE_AA)

    # Landmark dots
    for lm in hand_lms.landmark:
        cx_, cy_ = int(lm.x * w), int(lm.y * h)
        cv2.circle(img, (cx_, cy_), 4, color, -1, cv2.LINE_AA)
        cv2.circle(img, (cx_, cy_), 4, COLORS['text_white'], 1, cv2.LINE_AA)

    # Index fingertip (landmark 8) and thumb (landmark 4) — pinch visualisation
    tip_idx = hand_lms.landmark[8]
    tip_thm = hand_lms.landmark[4]
    tx, ty = int(tip_idx.x * w), int(tip_idx.y * h)
    tgx, tgy = int(tip_thm.x * w), int(tip_thm.y * h)

    # Pinch line color: white→yellow→green
    if pinch_dist < 30:
        pinch_col = COLORS['green_neon']
    elif pinch_dist < 60:
        t = (pinch_dist - 30) / 30
        pinch_col = (
            int(COLORS['green_neon'][0] * (1-t) + COLORS['yellow'][0] * t),
            int(COLORS['green_neon'][1] * (1-t) + COLORS['yellow'][1] * t),
            int(COLORS['green_neon'][2] * (1-t) + COLORS['yellow'][2] * t),
        )
    else:
        pinch_col = COLORS['text_white']

    thickness = max(1, int(6 - pinch_dist / 15))
    cv2.line(img, (tx, ty), (tgx, tgy), pinch_col, thickness, cv2.LINE_AA)

    # Glow circles at fingertips
    draw_glow_circle(img, (tx, ty), 10, color, intensity=0.5)
    cv2.circle(img, (tx, ty), 10, color, -1, cv2.LINE_AA)
    cv2.circle(img, (tgx, tgy), 10, color, -1, cv2.LINE_AA)

    # Wrist badge
    wrist = hand_lms.landmark[0]
    wx, wy = int(wrist.x * w), int(wrist.y * h)
    badge_text = label[0]  # "L" or "R"
    cv2.circle(img, (wx, wy), 18, color, -1, cv2.LINE_AA)
    cv2.circle(img, (wx, wy), 18, COLORS['text_white'], 2, cv2.LINE_AA)
    cv2.putText(img, badge_text, (wx - 7, wy + 6),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, COLORS['text_white'], 2, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════
# UI OVERLAY
# ═══════════════════════════════════════════════════════════════

def render_typed_text(img, typed_text: str, cursor_visible: bool):
    """
    Renders the live typed text in a glassmorphism box at top-left.
    Includes word-wrap and blinking cursor.
    """
    box_x, box_y = 30, 30
    box_w, box_h = 620, 90
    draw_glassmorphism_box(img, box_x, box_y, box_w, box_h,
                            blur_amount=25, alpha=0.65,
                            border_color=COLORS['cyan_neon'], radius=10)

    # Header label
    cv2.putText(img, "TYPED TEXT", (box_x + 10, box_y + 18),
                cv2.FONT_HERSHEY_PLAIN, 1.0, COLORS['cyan_neon'], 1, cv2.LINE_AA)

    # Display last 45 chars with word wrap
    display = typed_text[-45:]
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.75
    line_h = 26

    # Simple word-wrap by character width
    ch_w = 13
    max_chars = box_w // ch_w - 2
    lines = []
    while len(display) > max_chars:
        lines.append(display[:max_chars])
        display = display[max_chars:]
    lines.append(display)

    for i, line in enumerate(lines[-2:]):   # Show last 2 lines
        txt_y = box_y + 40 + i * line_h
        draw_text_with_shadow(img, line, (box_x + 12, txt_y),
                              font, font_scale,
                              COLORS['text_white'], (0, 0, 0), 1)

    # Blinking cursor
    if cursor_visible:
        last_line = lines[-1]
        cursor_x = box_x + 12 + len(last_line) * ch_w
        cursor_y_top = box_y + 40 + (min(len(lines), 2) - 1) * line_h - 18
        cursor_y_bot = cursor_y_top + 22
        cv2.line(img, (cursor_x, cursor_y_top),
                 (cursor_x, cursor_y_bot), COLORS['cyan_neon'], 2)


def render_status_panel(img, fps: float,
                         left_detected: bool, right_detected: bool,
                         left_pinch_dist: float, right_pinch_dist: float):
    """
    Renders FPS counter, hand detection status, and pinch confidence meters.
    """
    # ─── FPS box (top-right) ───
    fps_x = img.shape[1] - 150
    fps_y = 30
    draw_glassmorphism_box(img, fps_x, fps_y, 120, 40,
                            blur_amount=15, alpha=0.6,
                            border_color=(100, 100, 100), radius=8)
    fps_color = (COLORS['green'] if fps > 25 else
                 COLORS['yellow'] if fps > 15 else COLORS['red'])
    fps_int = int(fps)
    cv2.putText(img, f"FPS: {fps_int}", (fps_x + 10, fps_y + 27),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, fps_color, 1, cv2.LINE_AA)

    # ─── Hand detection status ───
    status_x = 30
    status_y = 140
    panel_h = 100
    draw_glassmorphism_box(img, status_x, status_y, 260, panel_h,
                            blur_amount=15, alpha=0.6,
                            border_color=COLORS['cyan_neon'], radius=8)

    hands_info = [
        ("LEFT  (Mouse)", left_detected,  COLORS['orange_hand'], left_pinch_dist),
        ("RIGHT (Keys)",  right_detected, COLORS['cyan_hand'],   right_pinch_dist),
    ]
    for i, (lbl, detected, hand_col, pdist) in enumerate(hands_info):
        y = status_y + 22 + i * 38
        mark = "OK" if detected else "--"
        col  = COLORS['green'] if detected else COLORS['red']
        cv2.putText(img, f"{lbl}: {mark}", (status_x + 10, y),
                    cv2.FONT_HERSHEY_PLAIN, 1.0, col, 1, cv2.LINE_AA)

        if detected:
            # Mini pinch bar
            bar_x = status_x + 10
            bar_y = y + 6
            bar_w = 240
            bar_h = 6
            cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                          (60, 60, 60), -1)
            fill = int(np.interp(pdist, [0, 120], [bar_w, 0]))
            fill = max(0, min(fill, bar_w))
            # Color fill: green→yellow→red
            if pdist < 40:
                bar_col = COLORS['green']
            elif pdist < 80:
                bar_col = COLORS['yellow']
            else:
                bar_col = COLORS['red']
            cv2.rectangle(img, (bar_x, bar_y),
                          (bar_x + fill, bar_y + bar_h), bar_col, -1)


# ═══════════════════════════════════════════════════════════════
# STARTUP ANIMATION
# ═══════════════════════════════════════════════════════════════

def render_startup_overlay(img, fade_alpha: float):
    """
    Renders a full-screen startup overlay that fades out.
    fade_alpha: 1.0 = fully visible, 0.0 = gone
    """
    if fade_alpha <= 0:
        return
    h, w = img.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)
    overlay[:] = (25, 15, 15)

    # Gradient lines (background decor)
    for i in range(0, w, 60):
        cv2.line(overlay, (i, 0), (i, h), (35, 25, 25), 1)
    for j in range(0, h, 60):
        cv2.line(overlay, (0, j), (w, j), (35, 25, 25), 1)

    cv2.addWeighted(overlay, fade_alpha, img, 1 - fade_alpha, 0, img)

    if fade_alpha > 0.2:
        title = "VIRTUAL KEYBOARD SYSTEM"
        t_size = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 1.4, 2)[0]
        tx = (w - t_size[0]) // 2
        ty = h // 2 - 20
        draw_text_with_shadow(img, title, (tx, ty),
                              cv2.FONT_HERSHEY_DUPLEX, 1.4,
                              COLORS['cyan_neon'], (0, 0, 0), 2)
        subtitle = "Initializing hand tracking..."
        s_size = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_PLAIN, 1.1, 1)[0]
        sx = (w - s_size[0]) // 2
        cv2.putText(img, subtitle, (sx, ty + 45),
                    cv2.FONT_HERSHEY_PLAIN, 1.1, COLORS['text_white'], 1, cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════
# CAMERA & MEDIAPIPE SETUP
# ═══════════════════════════════════════════════════════════════

cap = cv2.VideoCapture(1)
cap.set(3, 1280)
cap.set(4, 720)

cv2.namedWindow('Virtual Keyboard', cv2.WINDOW_NORMAL)
cv2.resizeWindow('Virtual Keyboard', 1600, 900)

mpHands = mp.solutions.hands
hands = mpHands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7
)

keyboard_ctrl = Controller()
os_mouse = MouseController()

# ═══════════════════════════════════════════════════════════════
# MOUSE CONTROL STATE
# ═══════════════════════════════════════════════════════════════

screen_w, screen_h = 1280, 832
frameR = 100
plocX, plocY = 0, 0
clocX, clocY = 0, 0
smoothening = 5
is_mouse_held = False

# ═══════════════════════════════════════════════════════════════
# BUILD BUTTON LIST
# ═══════════════════════════════════════════════════════════════

x_start = 580
y_start = 230

buttonList: list[Button] = []
caps_lock = False   # Caps lock state

def build_button_list(caps: bool) -> list[Button]:
    """Builds the full button list based on caps lock state."""
    bl = []
    for i, row in enumerate(KEY_ROWS):
        for j, key in enumerate(row):
            label = key.upper() if caps else key.upper()  # all-caps keys; lower body if not caps
            x_pos = KEYBOARD_CONFIG['key_spacing'] * j + x_start
            y_pos = KEYBOARD_CONFIG['key_spacing'] * i + y_start
            bl.append(Button([x_pos, y_pos], label))

    spacing = KEYBOARD_CONFIG['key_spacing']
    # Space bar
    space_w = spacing * 6 - 10
    space_x = x_start + spacing * 2
    space_y = y_start + spacing * 3
    bl.append(Button([space_x, space_y], "Space", size=[space_w, 50]))

    # Backspace
    back_x = x_start + spacing * 10 + 10
    back_y = y_start + spacing
    bl.append(Button([back_x, back_y], "←", size=[70, 50]))

    # Caps Lock
    caps_x = x_start - 95
    caps_y = y_start + spacing
    bl.append(Button([caps_x, caps_y], "CAPS", size=[80, 50]))

    return bl

buttonList = build_button_list(caps_lock)

# Keyboard background bounding box
spacing = KEYBOARD_CONFIG['key_spacing']
kb_x = x_start - 110
kb_y = y_start - 30
kb_w = spacing * 10 - 10 + 200
kb_h = spacing * 4 - 10 + 70

# ═══════════════════════════════════════════════════════════════
# RUNTIME STATE
# ═══════════════════════════════════════════════════════════════

typed_text: str = ""
clicked = False
delay_counter = 0
active_animations: list[KeyAnimation] = []
frame_count = 0
prev_time = time.time()
fps = 30.0

# Backspace cooldown (prevent multiple rapid deletions per pinch hold)
last_backspace_time: float = 0.0
backspace_cooldown: float = 0.25   # seconds between repeated backspace actions

# Startup fade state
startup_frames = 60   # ~2 seconds at 30fps
startup_done = False
startup_alpha = 1.0

# Blinking cursor
cursor_blink_rate = 20   # frames between blinks
cursor_visible = True

# Per-hand pinch distances (for status bar)
left_pinch_dist  = 100.0
right_pinch_dist = 100.0
left_detected    = False
right_detected   = False

# Currently clicked button (for rendering frame-accurate click state)
clicked_button = None

# ═══════════════════════════════════════════════════════════════
# MAIN LOOP
# ═══════════════════════════════════════════════════════════════

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    frame_count += 1

    # ── FPS calculation ──
    cur_time = time.time()
    elapsed = cur_time - prev_time
    fps = 0.95 * fps + 0.05 * (1.0 / max(elapsed, 1e-5))
    prev_time = cur_time

    # ── Cursor blink ──
    if frame_count % cursor_blink_rate == 0:
        cursor_visible = not cursor_visible

    # ── MediaPipe hand detection ──
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    hovered_button   = None
    is_kb_pinching   = False
    left_detected    = False
    right_detected   = False

    if results.multi_hand_landmarks and results.multi_handedness:
        for handLms, handedness in zip(results.multi_hand_landmarks,
                                       results.multi_handedness):
            label = handedness.classification[0].label
            h_, w_, _ = img.shape

            thumb = handLms.landmark[4]
            index = handLms.landmark[8]
            x1, y1 = int(index.x * w_), int(index.y * h_)
            x2, y2 = int(thumb.x * w_), int(thumb.y * h_)
            distance = math.hypot(x2 - x1, y2 - y1)

            if label == "Right":
                right_detected = True
                right_pinch_dist = distance

                # Determine hover
                for button in buttonList:
                    bx_, by_ = button.pos
                    bw_, bh_ = button.size
                    if bx_ < x1 < bx_ + bw_ and by_ < y1 < by_ + bh_:
                        hovered_button = button
                        break

                is_kb_pinching = distance < 40

                # Render right hand (cyan)
                render_hand_tracking(img, handLms, "Right",
                                     COLORS['cyan_hand'], img.shape,
                                     distance, is_kb_pinching)

            elif label == "Left":
                left_detected = True
                left_pinch_dist = distance

                # Mouse movement
                screen_x = np.interp(x1, (frameR, w_ - frameR), (0, screen_w))
                screen_y = np.interp(y1, (frameR, h_ - frameR), (0, screen_h))
                clocX = plocX + (screen_x - plocX) / smoothening
                clocY = plocY + (screen_y - plocY) / smoothening
                os_mouse.position = (clocX, clocY)
                plocX, plocY = clocX, clocY

                # Mouse click on pinch
                if distance < 40:
                    if not is_mouse_held:
                        os_mouse.press(MouseButton.left)
                        is_mouse_held = True
                else:
                    if is_mouse_held:
                        os_mouse.release(MouseButton.left)
                        is_mouse_held = False

                # Render left hand (orange)
                render_hand_tracking(img, handLms, "Left",
                                     COLORS['orange_hand'], img.shape,
                                     distance, distance < 40)

    # ── Render keyboard background + keys ──
    render_keyboard(img, buttonList, hovered_button, active_animations,
                    frame_count, is_kb_pinching, clicked_button, caps_lock)

    # ── Key press logic ──
    clicked_button = None
    if is_kb_pinching and hovered_button and not clicked:
        btn = hovered_button
        clicked_button = btn
        clicked = True
        delay_counter = 0

        # Start animation for this key
        active_animations.append(KeyAnimation(btn, frame_count))

        # Caps Lock toggle
        if btn.text == "CAPS":
            caps_lock = not caps_lock
            buttonList = build_button_list(caps_lock)

        # Backspace — with cooldown so a held pinch doesn't nuke the whole buffer
        elif btn.text == "←":
            now = time.time()
            if now - last_backspace_time >= backspace_cooldown:
                keyboard_ctrl.press(Key.backspace)
                keyboard_ctrl.release(Key.backspace)
                if typed_text:
                    typed_text = typed_text[:-1]
                last_backspace_time = now
                play_key_sound(is_space=False)

        # Space
        elif btn.text == "Space":
            keyboard_ctrl.press(Key.space)
            keyboard_ctrl.release(Key.space)
            typed_text += " "
            play_key_sound(is_space=True)

        # Regular key
        else:
            char = btn.text.lower() if not caps_lock else btn.text.upper()
            keyboard_ctrl.press(char)
            keyboard_ctrl.release(char)
            typed_text += char
            play_key_sound(is_space=False)

        # Limit display buffer
        if len(typed_text) > 120:
            typed_text = typed_text[-120:]

    # Release click after debounce
    if clicked:
        delay_counter += 1
        if delay_counter > 15:
            clicked = False
            clicked_button = None

    # ── Prune finished animations ──
    active_animations = [a for a in active_animations
                         if not a.is_done(frame_count)]

    # ── Render UI overlays ──
    render_typed_text(img, typed_text, cursor_visible)
    render_status_panel(img, fps,
                         left_detected, right_detected,
                         left_pinch_dist, right_pinch_dist)

    # ── Startup fade-out ──
    if frame_count <= startup_frames:
        startup_alpha = 1.0 - (frame_count / startup_frames)
        render_startup_overlay(img, startup_alpha)

    cv2.imshow("Virtual Keyboard", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()