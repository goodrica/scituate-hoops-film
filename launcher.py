"""Sport picker launcher — the program's front screen.

Double-click via basketball_film.bat (or run `python launcher.py`).
Pick a sport, then the seeder app opens configured for that sport.
"""
from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).parent
SPORTS = ["basketball", "soccer", "baseball"]
SPORT_INFO = {
    "basketball": ("Basketball", "Game film: shots, rebounds, turnovers, heatmap (ready)"),
    "soccer": ("Soccer", "Shots on goal, fouls, possession (engine in progress)"),
    "baseball": ("Baseball", "Pitches, hits, outs (engine in progress)"),
}


def launch(sport: str):
    subprocess.Popen([sys.executable, str(ROOT / "seeder_app.py"), "--sport", sport],
                     cwd=str(ROOT))
    root.destroy()


root = tk.Tk()
root.title("Film Studio — pick a sport")
root.geometry("420x300")
ttk.Label(root, text="Which sport are we working on?", font=("Segoe UI", 14, "bold")).pack(pady=(24, 16))
for sport in SPORTS:
    name, desc = SPORT_INFO[sport]
    b = ttk.Button(root, text=f"{name}\n{desc}", width=38, command=lambda s=sport: launch(s))
    b.pack(pady=6)
ttk.Label(root, text="Tip: drop full-game footage into data/full_games first —\n"
                     "the launcher batch file chunks it before this screen opens.",
         foreground="#666").pack(pady=(16, 0))
root.mainloop()
