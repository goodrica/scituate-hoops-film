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

ROOT = Path(__file__).parent
SPORTS = {
    "basketball": ("Basketball", "READY — shots, rebounds, turnovers, heatmap, full-game chunking"),
    "soccer": ("Soccer", "ENGINE STAGED — player/referee/ball detection + pitch map; events next"),
    "baseball": ("Baseball", "STAGED — diamond map, labels, event tags + web section ready; detection engine next"),
}


def launch(sport: str):
    subprocess.Popen([sys.executable, str(ROOT / "seeder_app.py"), "--sport", sport], cwd=str(ROOT))


root = tk.Tk()
root.title("Film Studio")
root.geometry("520x360")
ttk.Label(root, text="Film Studio — pick a sport tab", font=("Segoe UI", 14, "bold")).pack(pady=(16, 8))

nb = ttk.Notebook(root)
nb.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
for sport, (name, desc) in SPORTS.items():
    tab = ttk.Frame(nb)
    nb.add(tab, text=name)
    ttk.Label(tab, text=name, font=("Segoe UI", 13, "bold")).pack(pady=(18, 4))
    ttk.Label(tab, text=desc, wraplength=420).pack(pady=4)
    ttk.Button(tab, text=f"Open {name} Seeder", command=lambda s=sport: launch(s)).pack(pady=12)

ttk.Label(root, text="Tip: drop full-game footage into data/full_games first — the launcher "
                     "batch file chunks it before this screen opens.",
         foreground="#666").pack(pady=(4, 12))
root.mainloop()
