"""Fullscreen tkinter UI for 9-point calibration."""

import tkinter as tk

GRID = [(fx, fy) for fy in (0.1, 0.5, 0.9) for fx in (0.1, 0.5, 0.9)]

BG = "#111111"
DOT = "#ff4444"
TEXT = "#eeeeee"


class CalibrationUI:
    """Draws one calibration point at a time; pump() keeps the UI alive."""

    def __init__(self, screen_w: int, screen_h: int):
        self.root = tk.Tk()
        self.root.title("eye_tracker calibration")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg=BG)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.w, self.h = screen_w, screen_h
        self._bind_escape()

    def _bind_escape(self):
        self.root.bind("<Escape>", lambda e: self.close())

    @property
    def open(self) -> bool:
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def pump(self):
        self.root.update()

    def show_point(self, fx: float, fy: float, label: str = ""):
        self.canvas.delete("all")
        x, y = fx * self.w, fy * self.h
        r = 8
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=DOT, outline="")
        self.canvas.create_text(x, y - 40, text=label, fill=TEXT, font=("sans", 16))
        self.pump()

    def close(self):
        self.root.destroy()
