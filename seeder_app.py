"""Basketball film seeding tool (Windows GUI).

Load a video, scrub/play, and click to mark:
  point labels: ball, rim, referee, our player, their player, coach, court landmark
  area labels (click-drag): bench area, ignore zone (e.g. the other basket)

Saves everything to a JSON file per video. "Export pipeline seeds" writes the
format that src/pipeline.py expects (ball / hoop / team_player / ref / calibration).

Run:  python seeder_app.py     (or double-click run_seeder.bat)
"""
from __future__ import annotations

import argparse
import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import yaml
from PIL import Image, ImageTk

from theme import apply_theme, style_plain_widget

ROOT = Path(__file__).parent

# label -> (color BGR for cv2 drawing, is_area)  (defaults; overridden by sport config)
LABELS = {
    "ball":         ((0, 140, 255), False),
    "rim":          ((0, 255, 0), False),
    "referee":      ((255, 200, 0), False),
    "our_player":   ((40, 40, 220), False),
    "their_player": ((220, 120, 40), False),
    "coach":        ((200, 0, 200), False),
    "court_point":  ((255, 0, 255), False),
    "bench":        ((0, 255, 255), True),
    "ignore":       ((60, 60, 60), True),
}

COURT_LANDMARKS = [
    "corner_tl", "corner_tr", "corner_bl", "corner_br",
    "half_tl", "half_tr",
    "key_tl", "key_tr", "key_bl", "key_br",
    "ft_left", "ft_right",
]

EVENT_TAGS = ["steal", "traveling", "double_dribble", "foul", "made_shot", "missed_shot",
              "rebound", "assist"]


def load_sport_config(sport: str) -> dict:
    path = ROOT / "configs" / "sports" / f"{sport}.yaml"
    if path.exists():
        cfg = yaml.safe_load(path.read_text())
        labels = {k: (tuple(v["color"]), v["area"]) for k, v in cfg.get("labels", {}).items()}
        if labels:
            global LABELS
            LABELS = labels
        global COURT_LANDMARKS, EVENT_TAGS
        COURT_LANDMARKS = cfg.get("landmarks", COURT_LANDMARKS)
        EVENT_TAGS = cfg.get("event_tags", EVENT_TAGS)
        return cfg
    return {}


class SeedStore:
    """Holds all seed entries; GUI-independent so it can be unit-tested."""

    def __init__(self):
        self.video: str = ""
        self.width: int = 0
        self.height: int = 0
        self.points: list[dict] = []   # {label, x, y, note?, frame}
        self.areas: list[dict] = []    # {label, rect:[x1,y1,x2,y2], frame}
        self.events: list[dict] = []    # {type, frame, team?, note?} human tags (steal, traveling, ...)
        self.team_names: dict = {}     # {"0": "Scituate", "1": "Cohasset"}

    def add_event_tag(self, tag: str, frame: int, team: int | None = None, note: str = ""):
        self.events.append({"type": tag, "frame": int(frame),
                            "team": team, "note": note})

    def add_point(self, label: str, x: float, y: float, note: str = "", frame: int = 0):
        self.points.append({"label": label, "x": round(x, 1), "y": round(y, 1),
                            "note": note, "frame": int(frame)})

    def add_area(self, label: str, rect: list[float], frame: int = 0):
        x1, y1, x2, y2 = rect
        self.areas.append({"label": label,
                           "rect": [round(min(x1, x2), 1), round(min(y1, y2), 1),
                                    round(max(x1, x2), 1), round(max(y1, y2), 1)],
                           "frame": int(frame)})

    def remove(self, kind: str, index: int):
        (self.points if kind == "point" else self.areas).pop(index)

    def to_dict(self) -> dict:
        return {"video": self.video, "width": self.width, "height": self.height,
                "team_names": self.team_names,
                "points": self.points, "areas": self.areas, "events": self.events}

    def export_training_jsonl(self, path: str):
        """One JSON object per line: ground-truth labels for future model training."""
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps({"video": self.video, "frame": e["frame"],
                                    "label": e["type"], "team": e.get("team"),
                                    "note": e.get("note", ""), "source": "human"}) + "\n")

    def save(self, path: str):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str) -> "SeedStore":
        d = json.loads(Path(path).read_text())
        s = cls()
        s.video = d.get("video", "")
        s.width = d.get("width", 0)
        s.height = d.get("height", 0)
        s.team_names = d.get("team_names", {})
        s.points = d.get("points", [])
        s.areas = d.get("areas", [])
        s.events = d.get("events", [])
        for p in s.points:
            p.setdefault("frame", 0)
        for a in s.areas:
            a.setdefault("frame", 0)
        return s

    def export_pipeline_seeds(self, path: str):
        """Convert to the format src/pipeline.py load_seeds() expects."""
        out: dict = {"calibration": {}}
        for p in self.points:
            x, y = p["x"], p["y"]
            if p["label"] == "ball":
                out["ball"] = [x - 15, y - 15, x + 15, y + 15]
            elif p["label"] == "rim":
                out.setdefault("hoop", [x - 25, y - 25, x + 25, y + 25])
            elif p["label"] == "our_player":
                out["team_player"] = [x - 20, y - 40, x + 20, y + 40]
            elif p["label"] == "referee":
                out["ref"] = [x - 20, y - 40, x + 20, y + 40]
            elif p["label"].endswith("_point"):
                note = p.get("note") or ""
                if note in COURT_LANDMARKS:
                    out["calibration"][note] = [x, y]
        Path(path).write_text(json.dumps(out, indent=2))


class SeederApp:
    def __init__(self, root: tk.Tk, sport: str = "basketball"):
        self.root = root
        self.sport = sport
        self.root.title(f"Film Studio Seeder — {sport.title()}")
        self.cap: cv2.VideoCapture | None = None
        self.video_path = ""
        self.fps = 30.0
        self.frame_count = 0
        self.frame_idx = 0
        self.playing = False
        self.store = SeedStore()
        self.seeds_path = ""
        self.active_label = "ball"
        self.show_all_frames = tk.BooleanVar(value=False)
        self.scale = 1.0
        self.drag_start: tuple[int, int] | None = None
        self.drag_rect_id = None
        self._after_id = None

        self._build_ui()
        self.root.bind("<space>", lambda e: self.toggle_play())
        self.root.bind("<Left>", lambda e: self.step(-1))
        self.root.bind("<Right>", lambda e: self.step(1))
        self.root.bind("<Key-.>", lambda e: self.step(10))
        self.root.bind("<Key-,>", lambda e: self.step(-10))

    # ---------- UI ----------
    def _build_ui(self):
        self._build_menu()
        top = ttk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(top, text="Open Video...", style="Accent.TButton", command=self.open_video).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(top, text="Open Seeds...", command=self.open_seeds).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Save Seeds", command=self.save_seeds).pack(side=tk.LEFT, padx=2)
        ttk.Button(top, text="Export pipeline seeds.json", command=self.export_pipeline).pack(side=tk.LEFT, padx=2)
        self.path_label = ttk.Label(top, text="no video loaded")
        self.path_label.pack(side=tk.LEFT, padx=8)

        mid = ttk.Frame(self.root)
        mid.pack(side=tk.TOP, fill=tk.X)
        self.play_btn = ttk.Button(mid, text="Play", command=self.toggle_play)
        self.play_btn.pack(side=tk.LEFT, padx=2)
        ttk.Button(mid, text="|<", command=lambda: self.seek(0)).pack(side=tk.LEFT)
        ttk.Button(mid, text="-1f", command=lambda: self.step(-1)).pack(side=tk.LEFT)
        ttk.Button(mid, text="+1f", command=lambda: self.step(1)).pack(side=tk.LEFT)
        self.slider = ttk.Scale(mid, from_=0, to=1000, orient=tk.HORIZONTAL, command=self.on_slider)
        self.slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        self.time_label = ttk.Label(mid, text="0 / 0")
        self.time_label.pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(mid, text="show seeds from all frames",
                        variable=self.show_all_frames, command=self.show_frame).pack(side=tk.LEFT, padx=6)
        ttk.Label(mid, text="Speed:").pack(side=tk.LEFT)
        self.speed = ttk.Combobox(mid, values=["0.25x", "0.5x", "1x", "2x", "4x"], width=4, state="readonly")
        self.speed.set("1x")
        self.speed.pack(side=tk.LEFT, padx=2)

        body = ttk.Frame(self.root)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(body, bg="black", width=960, height=540, highlightthickness=0)
        style_plain_widget(self.canvas, "canvas")
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        side = ttk.Frame(body, width=260)
        side.pack(side=tk.RIGHT, fill=tk.Y)
        side.pack_propagate(False)
        ttk.Label(side, text="Click label:").pack(anchor=tk.W, padx=4, pady=(4, 0))
        self.label_var = tk.StringVar(value=self.active_label)
        for label in LABELS:
            rb = ttk.Radiobutton(side, text=label.replace("_", " "), variable=self.label_var,
                                 value=label, command=self.on_label_change)
            rb.pack(anchor=tk.W, padx=12)
        ttk.Label(side, text="Field landmark (for field/court points):").pack(anchor=tk.W, padx=4, pady=(8, 0))
        self.landmark_var = tk.StringVar(value=COURT_LANDMARKS[0])
        ttk.Combobox(side, textvariable=self.landmark_var, values=COURT_LANDMARKS,
                     state="readonly").pack(fill=tk.X, padx=4)
        ttk.Label(side, text="Team names (0 = our team, 1 = theirs):").pack(anchor=tk.W, padx=4, pady=(8, 0))
        names = ttk.Frame(side)
        names.pack(fill=tk.X, padx=4)
        self.team0_var = tk.StringVar(value="Scituate")
        self.team1_var = tk.StringVar(value="Cohasset")
        ttk.Entry(names, textvariable=self.team0_var, width=12).pack(side=tk.LEFT)
        ttk.Entry(names, textvariable=self.team1_var, width=12).pack(side=tk.LEFT, padx=2)
        ttk.Button(side, text="Apply team names", command=self.apply_team_names).pack(fill=tk.X, padx=4, pady=2)
        ttk.Separator(side).pack(fill=tk.X, padx=4, pady=4)
        ttk.Label(side, text="Quick event tags (stamp at current frame):").pack(anchor=tk.W, padx=4)
        ttk.Label(side, text="Tag team:").pack(anchor=tk.W, padx=4)
        self.tag_team_var = tk.IntVar(value=0)
        tr = ttk.Frame(side); tr.pack(fill=tk.X, padx=4)
        ttk.Radiobutton(tr, text="Scituate", variable=self.tag_team_var, value=0).pack(side=tk.LEFT)
        ttk.Radiobutton(tr, text="Cohasset", variable=self.tag_team_var, value=1).pack(side=tk.LEFT)
        tags = ttk.Frame(side); tags.pack(fill=tk.X, padx=4, pady=2)
        for i, t in enumerate(EVENT_TAGS):
            ttk.Button(tags, text=t, width=10,
                       command=lambda t=t: self.stamp_tag(t)).grid(row=i // 2, column=i % 2, padx=1, pady=1)
        ttk.Button(side, text="Export training labels (JSONL)", command=self.export_training).pack(fill=tk.X, padx=4, pady=4)
        ttk.Button(side, text="Delete selected seed", style="Danger.TButton", command=self.delete_selected).pack(fill=tk.X, padx=4, pady=4)
        ttk.Separator(side).pack(fill=tk.X, padx=4)
        ttk.Label(side, text="Seeds:").pack(anchor=tk.W, padx=4)
        self.listbox = tk.Listbox(side, selectmode=tk.SINGLE)
        style_plain_widget(self.listbox, "list")
        self.listbox.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="Save Project", command=self.save_project)
        file_menu.add_command(label="Export pipeline seeds.json", command=self.export_pipeline)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.destroy)
        menubar.add_cascade(label="File", menu=file_menu)
        report_menu = tk.Menu(menubar, tearoff=0)
        report_menu.add_command(label="Print Stats Report", command=self.print_report)
        menubar.add_cascade(label="Report", menu=report_menu)
        self.root.config(menu=menubar)

    def save_project(self):
        """Bundle seeds + any analysis outputs for this video into one project file."""
        if not self.video_path:
            messagebox.showwarning("No video", "Open a video first")
            return
        stem = Path(self.video_path).stem
        project = {"video": self.video_path, "sport": getattr(self, "sport", "basketball"),
                   "seeds": self.store.to_dict(), "outputs": {}}
        for cand in [ROOT / "outputs" / f"{stem}_seeded", ROOT / "outputs" / stem,
                     ROOT / "outputs" / f"{stem}_summary"]:
            if cand.exists():
                for f in cand.glob("*.json"):
                    project["outputs"][f.name] = json.loads(f.read_text())
                break
        path = filedialog.asksaveasfilename(defaultextension=".project.json",
                                            initialfile=f"{stem}.project.json",
                                            filetypes=[("Project", "*.project.json")])
        if path:
            Path(path).write_text(json.dumps(project, indent=2))
            messagebox.showinfo("Saved", path)

    def print_report(self):
        """Well-formatted stats report for the loaded clip (or its game summary)."""
        if not self.video_path:
            messagebox.showwarning("No video", "Open a video first")
            return
        stem = Path(self.video_path).stem
        lines = [f"FILM STUDIO REPORT — {stem}", "=" * 60, ""]
        stats = None
        cands = sorted((ROOT / "outputs").glob("*/stats.json"))
        cands.sort(key=lambda c: 0 if ("seeded" in c.parent.name or "summary" in c.parent.name) else 1)
        for cand in cands:
            try:
                s = json.loads(cand.read_text())
            except Exception:
                continue
            if s.get("video", "").endswith(Path(self.video_path).name):
                stats = s
                break
        if stats is None:
            lines.append("No analysis outputs found yet for this clip.")
            lines.append("Run: python -m src.pipeline --video <clip> --seeds <clip>.seeds.json")
        else:
            names = self.store.team_names or {}
            for team, s in stats.get("teams", {}).items():
                t = names.get(str(team), str(team))
                lines.append(f"{t}:  FG {s.get('FGM',0)}/{s.get('FGA',0)} ({s.get('FG%')})  "
                             f"3PT {s.get('3PM',0)}/{s.get('3PA',0)}  REB {s.get('rebounds',0)} "
                             f"(off {s.get('off_rebounds',0)}/def {s.get('def_rebounds',0)})  "
                             f"TO {s.get('turnovers',0)}  STL {s.get('steals',0)}  "
                             f"POSS {s.get('possessions',0)} (no-shot {s.get('empty_possessions',0)})")
            lines += ["", "SHOTS:"]
            for sh in stats.get("shots", []):
                lines.append(f"  frame {sh['frame']}: team {sh.get('team')} player {sh.get('player')} "
                             f"-> {sh.get('result')} {'3PT' if sh.get('is_three') else ''}")
            if stats.get("tags"):
                lines += ["", "HUMAN TAGS: " + ", ".join(f"{k}x{v}" for k, v in stats["tags"].items())]
        report = "\n".join(lines)

        win = tk.Toplevel(self.root)
        apply_theme(win)
        win.title(f"Report — {stem}")
        win.geometry("720x520")
        txt = tk.Text(win, wrap=tk.WORD)
        style_plain_widget(txt, "text")
        txt.insert("1.0", report)
        txt.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        def do_print():
            import os, tempfile
            p = Path(tempfile.gettempdir()) / f"report_{stem}.txt"
            p.write_text(report)
            os.startfile(str(p), "print")  # Windows: sends to default printer
        ttk.Button(win, text="Print", command=do_print).pack(pady=6)

    def on_label_change(self):
        self.active_label = self.label_var.get()

    def apply_team_names(self):
        self.store.team_names = {"0": self.team0_var.get().strip() or "0",
                                 "1": self.team1_var.get().strip() or "1"}

    def stamp_tag(self, tag: str):
        self.store.add_event_tag(tag, self.frame_idx, team=self.tag_team_var.get())
        self.refresh_list()

    def export_training(self):
        path = filedialog.asksaveasfilename(defaultextension=".jsonl",
                                            initialfile="training_labels.jsonl",
                                            filetypes=[("JSONL", "*.jsonl")])
        if path:
            self.store.export_training_jsonl(path)
            messagebox.showinfo("Exported", f"{len(self.store.events)} labels -> {path}")

    # ---------- video ----------
    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mov *.avi *.mkv"), ("All", "*.*")])
        if not path:
            return
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open video")
            return
        self.video_path = path
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.store.video = path
        self.store.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.store.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.frame_idx = 0
        self.slider.config(to=max(1, self.frame_count - 1))
        self.path_label.config(text=Path(path).name)
        self.show_frame()

    def open_seeds(self):
        path = filedialog.askopenfilename(filetypes=[("Seeds", "*.json"), ("All", "*.*")])
        if not path:
            return
        self.store = SeedStore.load(path)
        self.seeds_path = path
        if self.store.team_names:
            self.team0_var.set(self.store.team_names.get("0", "0"))
            self.team1_var.set(self.store.team_names.get("1", "1"))
        self.refresh_list()
        self.show_frame()

    def save_seeds(self):
        if not self.seeds_path:
            self.seeds_path = filedialog.asksaveasfilename(
                defaultextension=".json",
                initialfile=(Path(self.video_path).stem + ".seeds.json" if self.video_path else "seeds.json"),
                filetypes=[("Seeds", "*.json")])
        if self.seeds_path:
            self.store.save(self.seeds_path)
            messagebox.showinfo("Saved", self.seeds_path)

    def export_pipeline(self):
        if not self.store.points and not self.store.areas:
            messagebox.showwarning("Nothing to export", "Add some seeds first")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            initialfile="seeds.json",
            filetypes=[("Seeds", "*.json")])
        if path:
            self.store.export_pipeline_seeds(path)
            messagebox.showinfo("Exported", f"{path}\nUse with: python -m src.pipeline --video <clip> --seeds {path}")

    def toggle_play(self):
        self.playing = not self.playing
        self.play_btn.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self._tick()

    def _tick(self):
        if not self.playing or self.cap is None:
            return
        self.step(1, advance_only=True)
        self._after_id = self.root.after(max(1, int(1000 / self.fps / float(self.speed.get().rstrip("x")))) , self._tick)

    def step(self, delta: int, advance_only: bool = False):
        if self.cap is None:
            return
        self.frame_idx = max(0, min(self.frame_count - 1, self.frame_idx + delta))
        if not advance_only:
            self.show_frame()
        else:
            self._read_and_show()

    def seek(self, idx: int):
        if self.cap is None:
            return
        self.frame_idx = max(0, min(self.frame_count - 1, int(idx)))
        self.show_frame()

    def on_slider(self, val):
        if self.cap is not None and int(float(val)) != self.frame_idx:
            self.seek(int(float(val)))

    def _read_and_show(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.frame_idx)
        ok, frame = self.cap.read()
        if ok:
            self._draw(frame)
            self.slider.set(self.frame_idx)
            self.time_label.config(text=f"{self.frame_idx} / {self.frame_count - 1}  ({self.frame_idx / self.fps:.1f}s)")

    def show_frame(self):
        if self.cap is None:
            return
        self._read_and_show()

    # ---------- drawing ----------
    def _draw(self, frame):
        disp = frame.copy()
        vh, vw = frame.shape[:2]
        cw = max(1, self.canvas.winfo_width())
        ch = max(1, self.canvas.winfo_height())
        self.scale = min(cw / vw, ch / vh)
        dw, dh = int(vw * self.scale), int(vh * self.scale)
        disp = cv2.resize(disp, (dw, dh))
        for a in self.store.areas:
            if not self.show_all_frames.get() and a.get("frame", 0) != self.frame_idx:
                continue
            color, _ = LABELS[a["label"]]
            x1, y1, x2, y2 = [v * self.scale for v in a["rect"]]
            cv2.rectangle(disp, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(disp, f'{a["label"]} f{a.get("frame", 0)}', (int(x1) + 4, int(y1) + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        for p in self.store.points:
            if not self.show_all_frames.get() and p.get("frame", 0) != self.frame_idx:
                continue
            color, _ = LABELS[p["label"]]
            x, y = p["x"] * self.scale, p["y"] * self.scale
            cv2.circle(disp, (int(x), int(y)), 7, color, -1)
            txt = p["label"] + (f" ({p['note']})" if p.get("note") else "") + f" f{p.get('frame', 0)}"
            cv2.putText(disp, txt, (int(x) + 10, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if self.drag_rect_id is not None:
            pass  # preview drawn on release; keep simple
        img = cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)
        self._tk_img = ImageTk.PhotoImage(Image.fromarray(img))
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self._tk_img)

    # ---------- mouse ----------
    def _to_video_coords(self, cx, cy):
        return cx / self.scale, cy / self.scale

    def on_click(self, event):
        self.drag_start = (event.x, event.y)

    def on_drag(self, event):
        if self.drag_start is None:
            return
        color, is_area = LABELS[self.active_label]
        if is_area:
            self.canvas.delete("dragpreview")
            self.canvas.create_rectangle(self.drag_start[0], self.drag_start[1],
                                         event.x, event.y, outline="#00ffff", tags="dragpreview")

    def on_release(self, event):
        if self.drag_start is None:
            return
        x0, y0 = self._to_video_coords(*self.drag_start)
        x1, y1 = self._to_video_coords(event.x, event.y)
        color, is_area = LABELS[self.active_label]
        self.canvas.delete("dragpreview")
        if is_area and abs(event.x - self.drag_start[0]) > 8 and abs(event.y - self.drag_start[1]) > 8:
            self.store.add_area(self.active_label, [x0, y0, x1, y1], frame=self.frame_idx)
        else:
            note = self.landmark_var.get() if self.active_label.endswith("_point") else ""
            self.store.add_point(self.active_label, x1, y1, note, frame=self.frame_idx)
        self.drag_start = None
        self.refresh_list()
        self.show_frame()

    def refresh_list(self):
        self.listbox.delete(0, tk.END)
        for i, p in enumerate(self.store.points):
            note = f" ({p['note']})" if p.get("note") else ""
            self.listbox.insert(tk.END, f"P{i} {p['label']}{note} @({p['x']:.0f},{p['y']:.0f}) f{p.get('frame', 0)}")
        for i, a in enumerate(self.store.areas):
            r = a["rect"]
            self.listbox.insert(tk.END, f"A{i} {a['label']} rect {r[0]:.0f},{r[1]:.0f}->{r[2]:.0f},{r[3]:.0f} f{a.get('frame', 0)}")
        for i, e in enumerate(self.store.events):
            self.listbox.insert(tk.END, f"E{i} TAG {e['type']} f{e['frame']} team={e.get('team')}")

    def delete_selected(self):
        sel = self.listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        n_pts = len(self.store.points)
        n_ar = len(self.store.areas)
        if idx < n_pts:
            self.store.remove("point", idx)
        elif idx < n_pts + n_ar:
            self.store.remove("area", idx - n_pts)
        else:
            self.store.events.pop(idx - n_pts - n_ar)
        self.refresh_list()
        self.show_frame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sport", default="basketball", choices=["basketball", "soccer", "baseball"])
    a = ap.parse_args()
    load_sport_config(a.sport)
    root = tk.Tk()
    apply_theme(root)
    root.geometry("1280x720")
    root.minsize(960, 600)
    SeederApp(root, sport=a.sport)
    root.mainloop()


if __name__ == "__main__":
    main()
