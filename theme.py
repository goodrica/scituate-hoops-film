"""Shared UI theme for the Windows tkinter apps (launcher.py, seeder_app.py).

Maps the web design tokens (web/tokens.css) onto ttk's "clam" theme so the
desktop apps match the web app: dark surfaces, blue primary, orange accent,
Inter-equivalent font (Segoe UI Variable). Plain tk widgets (Listbox, Canvas,
Text, Menu) cannot be styled through ttk, so style_plain_widget() covers them.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

TOKENS = {
    "bg_app": "#0F1115",
    "bg_surface": "#161A20",
    "bg_elevated": "#1C212B",
    "bg_sunken": "#0B0D11",
    "border": "#262B36",
    "border_strong": "#313949",
    "text": "#E8EAF0",
    "muted": "#9AA3B2",
    "primary": "#4F8CFF",
    "primary_hover": "#6BA0FF",
    "primary_active": "#3D78E8",
    "accent": "#FF8C1A",
    "danger": "#EF4444",
    "success": "#22C55E",
    "on_primary": "#FFFFFF",
    "font": ("Segoe UI Variable", 10),
    "font_sm": ("Segoe UI Variable", 9),
    "font_bold": ("Segoe UI Variable", 10, "bold"),
    "font_title": ("Segoe UI Variable", 14, "bold"),
    "font_mono": ("Consolas", 10),
}


def apply_theme(root: tk.Misc) -> ttk.Style:
    t = TOKENS
    root.configure(bg=t["bg_app"])
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=t["bg_app"], foreground=t["text"],
                    bordercolor=t["border"], focuscolor=t["primary"],
                    lightcolor=t["bg_elevated"], darkcolor=t["bg_sunken"],
                    troughcolor=t["bg_sunken"], font=t["font"])

    style.configure("TFrame", background=t["bg_app"])
    style.configure("Surface.TFrame", background=t["bg_surface"])
    style.configure("Card.TFrame", background=t["bg_surface"])
    style.configure("Sunken.TFrame", background=t["bg_sunken"])

    style.configure("TLabel", background=t["bg_app"], foreground=t["text"], font=t["font"])
    style.configure("Surface.TLabel", background=t["bg_surface"], foreground=t["text"])
    style.configure("Muted.TLabel", background=t["bg_app"], foreground=t["muted"], font=t["font_sm"])
    style.configure("Surface.Muted.TLabel", background=t["bg_surface"], foreground=t["muted"], font=t["font_sm"])
    style.configure("Title.TLabel", background=t["bg_app"], foreground=t["text"], font=t["font_title"])
    style.configure("Heading.TLabel", background=t["bg_app"], foreground=t["text"], font=t["font_bold"])

    style.configure("TButton", background=t["bg_elevated"], foreground=t["text"],
                    bordercolor=t["border_strong"], padding=(12, 6), font=t["font"])
    style.map("TButton",
              background=[("disabled", t["bg_app"]), ("pressed", t["bg_sunken"]), ("active", t["bg_elevated"])],
              foreground=[("disabled", t["muted"])],
              bordercolor=[("active", t["muted"])])
    style.configure("Accent.TButton", background=t["primary"], foreground=t["on_primary"],
                    bordercolor=t["primary"], padding=(12, 6), font=t["font_bold"])
    style.map("Accent.TButton",
              background=[("disabled", t["bg_elevated"]), ("pressed", t["primary_active"]), ("active", t["primary_hover"])],
              foreground=[("disabled", t["muted"])])
    style.configure("Danger.TButton", background=t["bg_elevated"], foreground=t["danger"],
                    bordercolor=t["border_strong"], padding=(12, 6))
    style.map("Danger.TButton", background=[("active", t["danger"])], foreground=[("active", t["on_primary"])])

    style.configure("TEntry", fieldbackground=t["bg_sunken"], foreground=t["text"],
                    bordercolor=t["border_strong"], insertcolor=t["text"], padding=4)
    style.map("TEntry", bordercolor=[("focus", t["primary"])],
              fieldbackground=[("disabled", t["bg_app"])])

    style.configure("TCombobox", fieldbackground=t["bg_sunken"], background=t["bg_elevated"],
                    foreground=t["text"], arrowcolor=t["muted"], bordercolor=t["border_strong"], padding=4)
    style.map("TCombobox",
              fieldbackground=[("readonly", t["bg_sunken"])],
              selectbackground=[("readonly", t["bg_elevated"])],
              selectforeground=[("readonly", t["text"])],
              bordercolor=[("focus", t["primary"])])

    for w in ("TCheckbutton", "TRadiobutton"):
        style.configure(w, background=t["bg_app"], foreground=t["text"],
                        indicatorcolor=t["bg_sunken"], font=t["font"])
        style.map(w, background=[("active", t["bg_app"])],
                  indicatorcolor=[("selected", t["primary"]), ("active", t["bg_elevated"])])

    style.configure("TScale", background=t["bg_app"], troughcolor=t["bg_sunken"],
                    bordercolor=t["border"], lightcolor=t["primary"], darkcolor=t["primary"])

    style.configure("TNotebook", background=t["bg_app"], bordercolor=t["border"])
    style.configure("TNotebook.Tab", background=t["bg_surface"], foreground=t["muted"],
                    padding=(18, 8), font=t["font"])
    style.map("TNotebook.Tab",
              background=[("selected", t["bg_elevated"]), ("active", t["bg_elevated"])],
              foreground=[("selected", t["text"])])

    style.configure("TSeparator", background=t["border"])

    for orient in ("Vertical", "Horizontal"):
        style.configure(f"{orient}.TScrollbar", background=t["bg_elevated"], troughcolor=t["bg_sunken"],
                        bordercolor=t["bg_app"], arrowcolor=t["muted"])
        style.map(f"{orient}.TScrollbar", background=[("active", t["border_strong"])])

    style.configure("Treeview", background=t["bg_surface"], fieldbackground=t["bg_surface"],
                    foreground=t["text"], bordercolor=t["border"], font=t["font"])
    style.map("Treeview", background=[("selected", t["primary"])], foreground=[("selected", t["on_primary"])])
    style.configure("Treeview.Heading", background=t["bg_sunken"], foreground=t["muted"],
                    font=t["font_bold"], relief="flat")

    root.option_add("*Font", t["font"])
    root.option_add("*Menu.background", t["bg_elevated"])
    root.option_add("*Menu.foreground", t["text"])
    root.option_add("*Menu.activeBackground", t["primary"])
    root.option_add("*Menu.activeForeground", t["on_primary"])
    root.option_add("*Menu.borderWidth", 0)
    root.option_add("*TCombobox*Listbox.background", t["bg_elevated"])
    root.option_add("*TCombobox*Listbox.foreground", t["text"])
    root.option_add("*TCombobox*Listbox.selectBackground", t["primary"])
    root.option_add("*TCombobox*Listbox.selectForeground", t["on_primary"])
    return style


def style_plain_widget(widget: tk.Widget, kind: str = "list") -> None:
    """Style non-ttk widgets (tk.Listbox / tk.Text / tk.Canvas) with the same tokens."""
    t = TOKENS
    if kind == "list":
        widget.configure(bg=t["bg_surface"], fg=t["text"], selectbackground=t["primary"],
                         selectforeground=t["on_primary"], highlightbackground=t["border"],
                         highlightcolor=t["primary"], relief="flat", font=t["font"])
    elif kind == "text":
        widget.configure(bg=t["bg_sunken"], fg=t["text"], insertbackground=t["text"],
                         highlightbackground=t["border"], relief="flat",
                         font=t["font_mono"], padx=8, pady=8)
    elif kind == "canvas":
        widget.configure(bg="black", highlightthickness=0)
