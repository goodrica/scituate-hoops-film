"""Sport launcher — tabbed front screen. Each sport is its own tab so the
basketball pipeline stays untouched; soccer/baseball engines plug in per tab.

Run via basketball_film.bat (or `python launcher.py`).
"""
from __future__ import annotations

import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from theme import TOKENS, apply_theme

ROOT = Path(__file__).parent
SPORTS = {
    "basketball": ("Basketball", "READY — shots, rebounds, turnovers, heatmap, full-game chunking"),
    "soccer": ("Soccer", "ENGINE STAGED — player/referee/ball detection + pitch map; events next"),
    "baseball": ("Baseball", "STAGED — diamond map + labels ready; engine next"),
}


def launch(sport: str):
    subprocess.Popen([sys.executable, str(ROOT / "seeder_app.py"), "--sport", sport], cwd=str(ROOT))


root = tk.Tk()
apply_theme(root)
root.title("Film Studio")
root.geometry("560x400")
root.minsize(480, 340)

ttk.Label(root, text="Film Studio", style="Title.TLabel").pack(pady=(20, 2))
ttk.Label(root, text="Pick a sport tab", style="Muted.TLabel").pack(pady=(0, 10))

nb = ttk.Notebook(root)
nb.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
for sport, (name, desc) in SPORTS.items():
    tab = ttk.Frame(nb, style="Surface.TFrame", padding=16)
    nb.add(tab, text=name)
    ttk.Label(tab, text=name, style="Heading.TLabel").pack(pady=(12, 4))
    ttk.Label(tab, text=desc, style="Surface.Muted.TLabel", wraplength=420).pack(pady=4)
    ttk.Button(tab, text=f"Open {name} Seeder", style="Accent.TButton",
               command=lambda s=sport: launch(s)).pack(pady=14)

ttk.Label(root, text="Tip: drop full-game footage into data/full_games first — the launcher "
                     "batch file chunks it before this screen opens.",
          style="Muted.TLabel", wraplength=500).pack(pady=(4, 14))
root.mainloop()
