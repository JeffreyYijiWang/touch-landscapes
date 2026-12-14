"""Read-only schematic views. No kinematic model or motion controls."""
import math
import tkinter as tk
from tkinter import ttk
import time


def rail_screen_x(position, left, right):
    return right - position / 1000 * (right - left)


class PositionView(ttk.Frame):
    def __init__(self, parent, refresh):
        super().__init__(parent, padding=12)
        self.sample = None
        self.rail = None
        self.connected = False
        self.busy = False
        row = ttk.Frame(self)
        row.pack(fill="x")
        ttk.Label(row, text="ROBOT & RAIL POSITION", font=("Segoe UI Semibold", 15)).pack(side="left")
        self.refresh_button = ttk.Button(row, text="Read position (no motion)", command=refresh)
        self.refresh_button.pack(side="right")
        self.auto = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="Refresh sensors while this tab is open and the controller is idle", variable=self.auto).pack(anchor="w", pady=6)
        self.readout = tk.StringVar(value="Connect the robot to read its position.")
        ttk.Label(self, textvariable=self.readout, wraplength=1000, font=("Segoe UI", 11)).pack(anchor="w", pady=(0, 8))
        self.canvas = tk.Canvas(self, background="#ffffff", highlightthickness=0, height=380)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        ttk.Label(self, text="Arm: physical sensor reading. Rail: estimated from completed commands.\nSchematic reach line, not joint geometry or a collision model. Views use separate scales; arm axes are relative to its base.",
                  wraplength=1000, font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 0))

    def update_position(self, sample, rail, connected, busy):
        self.sample, self.rail, self.connected, self.busy = sample, rail, connected, busy
        parts = []
        if sample and connected:
            position, stamp = sample
            reach = math.hypot(position["x"], position["y"])
            parts.append(f"X {position['x']:.1f}   Y {position['y']:.1f}   Z {position['z']:.1f} mm   |   Horizontal reach {reach:.1f} mm")
            parts.append(f"Arm sample: {max(0, time.monotonic() - stamp):.0f} seconds ago")
        else:
            parts.append("Arm position unknown — read sensors after connecting")
        parts.append(f"Rail: {rail:.1f} mm left of right-hand home" if rail is not None and connected else "Rail position unknown — home the rail first")
        if busy:
            parts.append("Controller busy • showing last available samples")
        self.readout.set("\n".join(parts))
        self.draw()

    def draw(self):
        c = self.canvas
        c.delete("all")
        w, h = max(600, c.winfo_width()), max(340, c.winfo_height())
        blue, ink, muted = "#1686df", "#19283d", "#69798b"
        c.create_text(24, 22, text="SLIDING RAIL  ·  BASE POSITION", anchor="w", fill=ink, font=("Segoe UI Semibold", 11))
        left, right, rail_y = 65, w - 65, 82
        c.create_line(left, rail_y, right, rail_y, fill="#d4e1ec", width=14)
        c.create_line(left, rail_y, right, rail_y, fill="#8da8bc", width=2)
        for mm in (0, 250, 500, 750, 1000):
            x = rail_screen_x(mm, left, right)
            c.create_line(x, rail_y + 10, x, rail_y + 17, fill=muted)
            c.create_text(x, rail_y + 29, text=f"{mm} mm", fill=muted, font=("Segoe UI", 9))
        c.create_text(left, 48, text="← LEFT (+)", anchor="w", fill=blue)
        c.create_text(right, 48, text="RIGHT (−) →   HOME", anchor="e", fill=blue)
        if self.connected and self.rail is not None:
            x = rail_screen_x(self.rail, left, right)
            c.create_rectangle(x-17, rail_y-16, x+17, rail_y+12, fill=blue, outline="")
            c.create_oval(x-7, rail_y-24, x+7, rail_y-10, fill=ink, outline="")
        else:
            c.create_text(w/2, rail_y-20, text="Carriage location unknown", fill=muted)
        top, bottom = 145, h - 35
        c.create_line(w/2, top, w/2, h-8, fill="#e2e8ef")
        c.create_text(24, top, text="TOP VIEW  ·  X / Y", anchor="w", fill=ink, font=("Segoe UI Semibold", 11))
        c.create_text(w/2+24, top, text="SIDE VIEW  ·  REACH / HEIGHT", anchor="w", fill=ink, font=("Segoe UI Semibold", 11))
        position = self.sample[0] if self.sample and self.connected else None
        # Autoscale for display only: do not change controller motion limits.
        extent = max(400, abs(position["x"]), abs(position["y"])) if position else 400
        negative_y = position is not None and position["y"] < 0
        scale = min((w/2-90)/(extent*2), (bottom-top-45)/(extent * (2 if negative_y else 1)))
        ox, oy = w/4, (top+bottom)/2 if negative_y else bottom
        c.create_line(35, oy, w/2-30, oy, fill="#c3cfdb")
        c.create_line(ox, oy, ox, top+25, fill="#c3cfdb", arrow="last")
        c.create_text(ox+15, top+28, text="+Y", fill=muted)
        c.create_text(w/2-35, oy-12, text="+X", fill=muted)
        reach = math.hypot(position["x"], position["y"]) if position else 0
        side_scale = min((w/2-95)/max(400, reach), (bottom-top-45)/max(400, abs(position["z"])*2)) if position else scale
        sx, sy = w/2+45, (top+bottom)/2+15
        c.create_line(sx, sy, w-25, sy, fill="#c3cfdb", arrow="last")
        c.create_text(w-30, sy+18, text="Reach →", anchor="e", fill=muted)
        c.create_line(sx, bottom, sx, top+25, fill="#c3cfdb", arrow="last")
        c.create_text(sx+18, top+28, text="+Z", fill=muted)
        for bx, by in ((ox, oy), (sx, sy)):
            c.create_rectangle(bx-14, by-5, bx+14, by+7, fill=ink, outline="")
            c.create_text(bx, by+18, text="Base", fill=muted, font=("Segoe UI", 9))
        if position:
            for bx, by, tx, ty in ((ox, oy, ox+position["x"]*scale, oy-position["y"]*scale),
                                   (sx, sy, sx+reach*side_scale, sy-position["z"]*side_scale)):
                c.create_line(bx, by, tx, ty, fill=blue, width=5, dash=(8, 4))
                c.create_oval(tx-6, ty-6, tx+6, ty+6, fill="#f29d38", outline="")
                c.create_text(tx, ty-15, text="Tool tip", fill=ink, font=("Segoe UI", 9))
        else:
            c.create_text(w/4, (top+bottom)/2, text="No arm sample", fill=muted)
            c.create_text(3*w/4, (top+bottom)/2, text="No arm sample", fill=muted)
