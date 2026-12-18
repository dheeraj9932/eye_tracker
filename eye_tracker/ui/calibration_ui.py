"""Fullscreen tkinter UI for calibration, validation, and the demo page."""

import tkinter as tk

BG = "#111111"
DOT = "#ff4444"
HIT = "#44dd44"
TEXT = "#eeeeee"
DIM = "#999999"
ACCENT = "#66aaff"


class CalibrationUI:
    """One tkinter window, several screen types; caller pumps events."""

    def __init__(self, screen_w: int, screen_h: int):
        self.root = tk.Tk()
        self.root.title("eye_tracker")
        self.root.attributes("-fullscreen", True)
        self.root.configure(bg=BG)
        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.w, self.h = screen_w, screen_h
        self._msg = ""
        self._pressed: str | None = None
        self.root.bind("<Escape>", lambda e: self.close())
        self.root.bind("<Key>", self._on_key)

    def _on_key(self, event):
        self._pressed = event.keysym

    @property
    def open(self) -> bool:
        try:
            return bool(self.root.winfo_exists())
        except tk.TclError:
            return False

    def pump(self):
        self.root.update()

    def set_message(self, text: str):
        self._msg = text

    # ---- screens ----

    def show_info(self, title: str, lines: list[str]):
        self.canvas.delete("all")
        self.canvas.create_text(self.w / 2, self.h / 2 - 120, text=title,
                                fill=ACCENT, font=("sans", 34, "bold"))
        for i, line in enumerate(lines):
            self.canvas.create_text(self.w / 2, self.h / 2 - 40 + i * 38, text=line,
                                    fill=TEXT, font=("sans", 20))
        self.canvas.create_text(self.w / 2, self.h - 60, text=self._msg,
                                fill=DIM, font=("sans", 16))
        self.pump()

    def show_point(self, fx: float, fy: float, label: str = ""):
        self.canvas.delete("all")
        x, y = fx * self.w, fy * self.h
        r = 9
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill=DOT, outline="")
        self.canvas.create_text(x, y - 45, text=label, fill=TEXT, font=("sans", 18))
        self.canvas.create_text(self.w / 2, self.h - 50, text=self._msg,
                                fill=DIM, font=("sans", 16))
        self.pump()

    def show_result(self, title: str, lines: list[str]):
        self.show_info(title, lines)

    def show_demo(self, target_xy: tuple[int, int], radius: int, gaze_xy: tuple[int, int] | None,
                  dwell_frac: float, score: int, mean_err_px: float | None):
        self.canvas.delete("all")
        tx, ty = target_xy
        self.canvas.create_oval(tx - radius, ty - radius, tx + radius, ty + radius,
                                outline=HIT if dwell_frac > 0 else ACCENT,
                                width=3, fill="")
        if dwell_frac > 0:
            rr = radius * dwell_frac
            self.canvas.create_oval(tx - rr, ty - rr, tx + rr, ty + rr,
                                    fill=HIT, outline="")
        if gaze_xy is not None:
            gx, gy = gaze_xy
            self.canvas.create_oval(gx - 5, gy - 5, gx + 5, gy + 5, fill="#ffaa00", outline="")
        err = f"{mean_err_px:.0f}" if mean_err_px is not None else "-"
        self.canvas.create_text(self.w / 2, 50, text=f"Score {score}", fill=TEXT, font=("sans", 28, "bold"))
        self.canvas.create_text(self.w / 2, 95, text=f"avg error {err} px   —  look at the target, hold to score   Esc to finish",
                                fill=DIM, font=("sans", 16))
        self.pump()

    def wait_for_keys(self, keys: set[str], timeout_s: float | None = None) -> str | None:
        """Block until one of `keys` is pressed, the window closes, or timeout."""
        self._pressed = None
        start = None
        import time
        t0 = time.time()
        while True:
            self.pump()
            if not self.open:
                return None
            if self._pressed in keys:
                k = self._pressed
                self._pressed = None
                return k
            if timeout_s is not None and time.time() - t0 > timeout_s:
                return None

    def close(self):
        self.root.destroy()
