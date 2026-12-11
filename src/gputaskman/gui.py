"""Graphical (non-terminal) front end for gputaskman, built on tkinter.

The GUI does not re-implement the Textual UI's decisions. It runs the TUI's own logic (app.GpuTaskManager)
headless: the same visible-row filter, summary rows, VRAM header, RAM/CPU panel, inspector, multi-GPU
handling and chart series, with fake widgets that capture what the TUI would show. This module only
draws that output: Rich text becomes styled tk text, and the TUI's block-character bars and sparklines
become native bars and charts. When upstream changes what is shown or why, the GUI follows.

Offline replay of `gputaskman record` files uses replay.py (load_recording, Playback, describe,
process_rows, peak_memory_index) the same way.

Run:  gputaskman-gui            (installed entry point, no console window on Windows)
      python -m gputaskman.gui  [--gpu N] [--interval S] [--no-host] [--no-system] [--replay FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import sys
import threading
import time
import tkinter as tk
from contextlib import ExitStack, contextmanager
from tkinter import filedialog, font as tkfont, messagebox, ttk

from rich.console import Console
from rich.markdown import Markdown
from rich.style import Style
from rich.terminal_theme import TerminalTheme
from rich.text import Text

from . import __version__
from . import app as tui
from .llm import gb
from .report import to_json_dict, to_text

GpuTaskManager = tui.GpuTaskManager

# ---------------------------------------------------------------------------------------------- theme

BG = "#1b1d21"
PANEL = "#23262b"
PANEL_2 = "#2b2f35"
FG = "#e6e6e6"
MUTED = "#9aa0a6"
GRID = "#353a41"
ACCENT = "#4ade80"
RED = "#f87171"
GREEN = "#4ade80"
FREE = "#3a3e44"  # the TUI's "░" remainder (grey27), slightly lifted so it reads on the dark panel

# Rich's standard colours ("magenta", "yellow"...) rendered with a palette that reads on a dark background.
THEME = TerminalTheme(
    (0x23, 0x26, 0x2b), (0xe6, 0xe6, 0xe6),
    [(0x3b, 0x3f, 0x46), (0xf8, 0x71, 0x71), (0x4a, 0xde, 0x80), (0xfa, 0xcc, 0x15),
     (0x60, 0xa5, 0xfa), (0xe8, 0x79, 0xf9), (0x22, 0xd3, 0xee), (0xe5, 0xe5, 0xe5)],
    [(0x6b, 0x70, 0x78), (0xfc, 0xa5, 0xa5), (0x86, 0xef, 0xac), (0xfd, 0xe0, 0x47),
     (0x93, 0xc5, 0xfd), (0xf0, 0xab, 0xfc), (0x67, 0xe8, 0xf9), (0xff, 0xff, 0xff)],
)

COLUMN_WIDTHS = {"PID": 75, "Process": 165, "Kind": 95, "Runtime": 140, "VRAM": 85, "Shared": 85, "Paged": 75,
                 "GPU%": 55, "3D": 45, "Copy": 50, "Video": 55, "RAM": 80, "CPU%": 55, "What's inside": 320,
                 "GPU": 45, "Note": 320}
RIGHT = {"PID", "VRAM", "Shared", "Paged", "GPU%", "3D", "Copy", "Video", "RAM", "CPU%", "GPU"}
SORT_FOR_COLUMN = {"VRAM": "VRAM", "GPU%": "GPU%", "Shared": "Shared", "Paged": "paged", "Process": "name",
                   "RAM": "RAM", "CPU%": "CPU%"}
TINTED_KINDS = ("LLM", "decision", "decision?", "embedding", "speech", "diffusion", "AI", "AI+video", "wsl-vm")


def style_of(style) -> Style:
    if isinstance(style, Style):
        return style
    try:
        return Style.parse(style or "")
    except Exception:
        return Style()


def color_hex(style, default: str = FG) -> str:
    color = style_of(style).color
    if color is None:
        return default
    try:
        return color.get_truecolor(THEME, foreground=True).hex
    except Exception:
        return default


def blend(color: str, other: str, t: float) -> str:
    a = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(other[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x * t + y * (1 - t)):02x}" for x, y in zip(a, b))


# ---------------------------------------------------------------------------------------------- headless TUI

class Tokens:
    """Stands in for app.stacked_bar / app.spark while the TUI renders: each call leaves a short marker in the
    text and remembers its arguments, so the GUI can draw a native bar or chart in exactly that place."""

    MARK = ""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def _token(self, item: tuple) -> str:
        self.items.append(item)
        return self.MARK + chr(0xE100 + len(self.items) - 1)

    def bar(self, parts, total, width) -> Text:
        return Text(self._token(("bar", [(float(v), s) for v, s in parts], float(total or 0), int(width))))

    def spark(self, values, width: int = 30, top: float = 100.0) -> str:
        return self._token(("spark", list(values)[-width:], int(width), float(top or 1)))

    def get(self, char: str) -> tuple | None:
        index = ord(char) - 0xE100
        return self.items[index] if 0 <= index < len(self.items) else None


_ACTIVE: list[Tokens] = []


@contextmanager
def capture():
    """Swap the TUI's text bars for markers while its render methods run (UI thread only)."""
    tokens = Tokens()
    saved = tui.stacked_bar, tui.spark
    tui.stacked_bar, tui.spark = tokens.bar, tokens.spark
    _ACTIVE.append(tokens)
    try:
        yield tokens
    finally:
        _ACTIVE.pop()
        tui.stacked_bar, tui.spark = saved


class FakeStatic:
    def __init__(self) -> None:
        self.content = None
        self.tokens: Tokens | None = None
        self.border_title = ""
        self.border_subtitle = ""
        self.version = 0

    def update(self, content="") -> None:
        self.content = content
        self.tokens = _ACTIVE[-1] if _ACTIVE else None
        self.version += 1


class FakeSelect:
    def __init__(self) -> None:
        self.value = -1
        self.options: list = []

    def set_options(self, options) -> None:
        self.options = list(options)


class FakeTable:
    def __init__(self) -> None:
        self.columns: dict[str, str] = {}
        self.rows: list[tuple[str, tuple]] = []
        self.border_subtitle = ""
        self.border_title = ""

    def add_column(self, label, key=None, **_kw) -> None:
        self.columns[str(key or label)] = str(label)

    def remove_column(self, key) -> None:
        self.columns.pop(str(key), None)

    def clear(self, columns: bool = False) -> None:
        self.rows = []
        if columns:
            self.columns = {}

    def add_row(self, *cells, key=None, **_kw) -> None:
        self.rows.append((str(key), cells))

    def get_row_index(self, key) -> int:
        for index, (k, _) in enumerate(self.rows):
            if k == str(key):
                return index
        raise KeyError(key)

    def move_cursor(self, **_kw) -> None:
        pass

    def focus(self, *_a, **_kw) -> None:
        pass


class _Size:
    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height


class Headless(GpuTaskManager):
    """The TUI app object, never run: its widgets are fakes and its render methods are called directly."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fakes = {"#procs": FakeTable(), "#device": FakeStatic(), "#system": FakeStatic(),
                      "#charts": FakeStatic(), "#chart-note": FakeStatic(), "#inspector": FakeStatic(),
                      "#chart-mode": FakeSelect()}
        self.columns_wide = 160
        GpuTaskManager.on_mount(self)  # the TUI's own column list (system columns included or not)

    @property
    def is_running(self) -> bool:
        return True

    @property
    def is_mounted(self) -> bool:
        return True

    @property
    def size(self):
        return _Size(self.columns_wide, 50)

    def query_one(self, selector, expect_type=None):
        return self.fakes[selector]

    def query(self, selector=None):
        return [self.fakes[selector]] if selector in self.fakes else []

    def poll(self) -> None:  # sampling is the GUI's Poller thread
        pass

    def render_charts(self) -> None:  # charts are drawn natively from chart_series
        pass

    def chart_note(self, index: int, snap) -> str:
        """The TUI's note under the charts (scales), for one GPU."""
        self.snap = snap
        self._use_history(index)
        self._clock_chart_label = self._clock_kind(snap)
        _grid, note = self._chart_content()
        return note


# ---------------------------------------------------------------------------------------------- sampling

class Poller(threading.Thread):
    """The TUI's poll loop on a plain thread: LiveCollectors on Windows, one Collector per GPU elsewhere."""

    def __init__(self, shim: Headless, out: queue.Queue, generation: int) -> None:
        super().__init__(daemon=True, name=f"gputaskman-poll-{generation}")
        self.shim, self.out, self.generation = shim, out, generation
        self.stop_event = threading.Event()
        self.paused = False

    def _post(self, kind: str, payload) -> None:
        self.out.put((self.generation, kind, payload))

    def run(self) -> None:
        shim = self.shim
        try:
            with ExitStack() as stack:
                GpuTaskManager._sample_host(shim)  # the first reading only primes the CPU rates
                if tui.BACKEND == "wddm":
                    live = tui.LiveCollectors(shim.gpu_index, collector_factory=tui.Collector,
                                              discover=tui.enumerate_adapters)
                    stack.callback(live.close)
                    sample = live.sample
                else:
                    indices = ([shim.gpu_index] if shim.gpu_index is not None else
                               list(range(len(tui.ordered_adapters(tui.enumerate_adapters())))) or [0])
                    collectors = []
                    for index in indices:
                        collector = tui.Collector(index, scan_budget=tui.Collector.SCAN_BUDGET / len(indices),
                                                  host=shim.host and not (tui.BACKEND == "wsl" and len(indices) > 1))
                        if tui.BACKEND == "wsl" and len(indices) > 1 and shim.host:
                            collector.host_status = "off (multi-GPU WSL host matching is not validated; use --gpu N)"
                        stack.callback(collector.close)
                        collectors.append(collector)

                    def sample():
                        return [collector.sample() for collector in collectors]
                self.stop_event.wait(0.5)  # engine utilisation is a rate: give the counters two samples
                while not self.stop_event.is_set():
                    if not self.paused:
                        started = time.perf_counter()
                        try:
                            snapshots = sample()
                            if shim.vllm_endpoints:
                                readings = shim.vllm_endpoints.sample()
                                for snapshot in snapshots:
                                    snapshot.vllm_endpoints = readings
                            host = GpuTaskManager._sample_host(shim)
                        except Exception as error:
                            self._post("error", f"Sampling failed: {type(error).__name__}: {error}")
                        else:
                            self._post("snap", (snapshots, host, time.perf_counter() - started))
                    self.stop_event.wait(self.interval())
        except Exception as error:  # degrade with a reason, never take the window down
            self._post("error", f"Cannot start the collector: {type(error).__name__}: {error}")

    def interval(self) -> float:
        return self.shim.interval

    def stop(self) -> None:
        self.stop_event.set()


# ---------------------------------------------------------------------------------------------- drawing

class Chart(tk.Canvas):
    """A small trend chart. None values are gaps (no reading); zero is drawn on the baseline."""

    def __init__(self, master, height: int = 74) -> None:
        super().__init__(master, height=height, bg=PANEL, highlightthickness=0, bd=0)
        self.title, self.color, self.unit, self.current = "", FG, "", ""
        self.values: list = []
        self.top = 100.0
        self.slots = 60
        self.bind("<Configure>", lambda _e: self.redraw())

    def set(self, values, top: float, title: str, unit: str, color: str, current: str) -> None:
        self.values, self.top = list(values), max(float(top or 0), 1e-9)
        self.slots = max(getattr(values, "maxlen", None) or 60, len(self.values), 2)
        self.title, self.unit, self.color, self.current = title, unit, color, current
        self.redraw()

    def redraw(self) -> None:
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 20:
            return
        x0, x1, y0, y1 = 8, w - 8, 22, h - 6
        for frac in (0.0, 0.5, 1.0):
            y = y1 - (y1 - y0) * frac
            self.create_line(x0, y, x1, y, fill=GRID, dash=(2, 3) if frac else ())
        self.create_text(x0, 4, anchor="nw", text=self.title, fill=self.color, font=("TkDefaultFont", 9, "bold"))
        self.create_text(x1, 4, anchor="ne", text=self.current, fill=FG, font=("TkDefaultFont", 9, "bold"))
        draw_series(self, self.values, self.slots, self.top, x0, x1, y0, y1, self.color)


def draw_series(canvas: tk.Canvas, values, slots: int, top: float, x0, x1, y0, y1, color: str,
                fill_alpha: float = 0.22) -> None:
    step = (x1 - x0) / max(slots - 1, 1)
    offset = slots - len(values)
    fill = blend(color, PANEL, fill_alpha)
    run: list[tuple[float, float]] = []

    def flush() -> None:
        if len(run) > 1:
            canvas.create_polygon(run[0][0], y1, *[c for p in run for c in p], run[-1][0], y1, fill=fill, outline="")
            canvas.create_line(*[c for p in run for c in p], fill=color, width=1.6)
        elif run:
            x, y = run[0]
            canvas.create_oval(x - 1.5, y - 1.5, x + 1.5, y + 1.5, fill=color, outline="")
        run.clear()

    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            flush()
            continue
        frac = min(max(v / top, 0.0), 1.0)
        run.append((x0 + (offset + i) * step, y1 - (y1 - y0) * frac))
    flush()


def bar_canvas(master, parts, total: float, width_px: int, height: int) -> tk.Canvas:
    c = tk.Canvas(master, width=width_px, height=height, bg=PANEL, highlightthickness=0, bd=0)
    c.create_rectangle(0, 1, width_px, height - 1, fill=FREE, outline="")
    x = 0.0
    for value, style in parts:
        w = (value / total) * width_px if total else 0
        w = min(max(w, 0), width_px - x)
        if w >= 0.5:
            c.create_rectangle(x, 1, x + w, height - 1, fill=color_hex(style, "#cbd5e1"), outline="")
            x += w
    return c


def spark_canvas(master, values, slots: int, top: float, width_px: int, height: int, color: str) -> tk.Canvas:
    c = tk.Canvas(master, width=width_px, height=height, bg=PANEL, highlightthickness=0, bd=0)
    c.create_line(0, height - 1, width_px, height - 1, fill=GRID)
    draw_series(c, values, max(slots, 2), top, 1, width_px - 1, 2, height - 1, color, 0.35)
    return c


class RichView(tk.Text):
    """Read-only text that renders Rich renderables (styles become tags) and turns Tokens into widgets."""

    def __init__(self, master, font, auto_height: bool = False, wrap: str = "none", **kw) -> None:
        super().__init__(master, bg=PANEL, fg=FG, bd=0, highlightthickness=0, font=font, wrap=wrap,
                         cursor="arrow", insertwidth=0, padx=8, pady=4, **kw)
        self.font = font
        self.auto_height = auto_height
        self._tags: dict[str, str] = {}
        self._widgets: list[tk.Widget] = []
        self.bind("<Key>", lambda e: None if (e.state & 0x4 and e.keysym.lower() in ("c", "a")) else "break")

    def columns(self) -> int:
        width = self.winfo_width()
        if width < 50:
            width = self.winfo_reqwidth()
        return max(80, (width - 24) // max(self.font.measure("0"), 1))

    def _tag(self, style: Style | None) -> str | None:
        if style is None or not style:
            return None
        key = str(style)
        if key in self._tags:
            return self._tags[key]
        name = f"s{len(self._tags)}"
        fg = color_hex(style, FG)
        if style.dim:
            fg = blend(fg, PANEL, 0.6)
        opts = {"foreground": fg}
        if style.bgcolor is not None:
            try:
                opts["background"] = style.bgcolor.get_truecolor(THEME, foreground=False).hex
            except Exception:
                pass
        if style.bold or style.italic:
            f = tkfont.Font(font=self.font)
            f.configure(weight="bold" if style.bold else "normal", slant="italic" if style.italic else "roman")
            opts["font"] = f
        if style.underline:
            opts["underline"] = True
        if style.strike:
            opts["overstrike"] = True
        self.tag_configure(name, **opts)
        self._tags[key] = name
        return name

    def show(self, renderable, tokens: Tokens | None = None, width: int | None = None,
             keep_scroll: bool = True) -> None:
        pos = self.yview()[0] if keep_scroll else 0.0
        for widget in self._widgets:
            widget.destroy()
        self._widgets.clear()
        self.delete("1.0", "end")
        if renderable is None:
            return
        width = width or self.columns()
        console = Console(width=width, color_system="truecolor", force_terminal=True, highlight=False,
                          emoji=False, legacy_windows=False, soft_wrap=False)
        lines = console.render_lines(renderable, console.options.update_width(width), pad=False, new_lines=False)
        char_w = max(self.font.measure("0"), 1)
        line_h = self.font.metrics("linespace")
        for n, line in enumerate(lines):
            if n:
                self.insert("end", "\n")
            for seg in line:
                if seg.control or not seg.text:
                    continue
                self._insert(seg.text, seg.style, tokens, char_w, line_h)
        while self.get("end-2c", "end-1c") == "\n":  # trailing blank lines
            self.delete("end-2c", "end-1c")
        if self.auto_height:
            self.configure(height=max(1, int(self.index("end-1c").split(".")[0])))
        self.yview_moveto(pos)

    def _insert(self, text: str, style: Style | None, tokens: Tokens | None, char_w: int, line_h: int) -> None:
        tag = self._tag(style)
        for part in re.split(f"({Tokens.MARK}.)", text):
            if not part:
                continue
            item = tokens.get(part[1]) if tokens and part[0] == Tokens.MARK and len(part) == 2 else None
            if item is None:
                self.insert("end", part, (tag,) if tag else ())
                continue
            if item[0] == "bar":
                _, parts, total, cols = item
                widget = bar_canvas(self, parts, total, cols * char_w, max(line_h - 3, 8))
            else:
                _, values, cols, top = item
                widget = spark_canvas(self, values, cols, top, cols * char_w, max(line_h - 2, 8),
                                      color_hex(style, ACCENT))
            self.window_create("end", window=widget, align="center")
            self._widgets.append(widget)


class ScrollFrame(ttk.Frame):
    """A vertically scrollable frame: the dashboard can be taller than its pane with several GPUs."""

    def __init__(self, master) -> None:
        super().__init__(master)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0)
        sb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window(0, 0, anchor="nw", window=self.inner)
        self.canvas.configure(yscrollcommand=sb.set)
        self.inner.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._win, width=e.width))
        sb.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.bind("<Enter>", lambda _e: self._wheel(True))
        self.bind("<Leave>", lambda _e: self._wheel(False))

    def _wheel(self, on: bool) -> None:
        if on:
            self.bind_all("<MouseWheel>", lambda e: self.canvas.yview_scroll(int(-e.delta / 120) or -1 * (e.delta > 0) or 1, "units"))
            self.bind_all("<Button-4>", lambda _e: self.canvas.yview_scroll(-2, "units"))
            self.bind_all("<Button-5>", lambda _e: self.canvas.yview_scroll(2, "units"))
        else:
            for seq in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                self.unbind_all(seq)


def fonts() -> tuple[tkfont.Font, tkfont.Font]:
    win = sys.platform == "win32"
    family = "Segoe UI" if win else ("SF Pro Text" if sys.platform == "darwin" else "DejaVu Sans")
    mono = "Consolas" if win else ("Menlo" if sys.platform == "darwin" else "DejaVu Sans Mono")
    for name in ("TkDefaultFont", "TkTextFont", "TkHeadingFont", "TkMenuFont"):
        try:
            tkfont.nametofont(name).configure(family=family, size=9)
        except tk.TclError:
            pass
    return tkfont.Font(family=mono, size=9), tkfont.Font(family=family, size=12, weight="bold")


def apply_style(root: tk.Misc) -> None:
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=BG, foreground=FG, fieldbackground=PANEL_2, bordercolor=GRID,
                lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL, focuscolor=ACCENT)
    s.configure("TFrame", background=BG)
    s.configure("Panel.TFrame", background=PANEL)
    s.configure("TLabel", background=BG, foreground=FG)
    s.configure("Panel.TLabel", background=PANEL, foreground=FG)
    s.configure("Title.TLabel", background=BG, foreground=MUTED, font=("TkDefaultFont", 9, "bold"))
    s.configure("Muted.TLabel", background=BG, foreground=MUTED)
    s.configure("Status.TLabel", background=PANEL_2, foreground=MUTED, padding=(8, 3))
    s.configure("TButton", background=PANEL_2, foreground=FG, padding=(9, 3), borderwidth=1)
    s.map("TButton", background=[("active", "#3a3f46"), ("pressed", "#2f4a6b")])
    s.configure("Accent.TButton", background="#2f4a6b")
    s.configure("TCheckbutton", background=BG, foreground=FG)
    s.map("TCheckbutton", background=[("active", BG)], indicatorcolor=[("selected", ACCENT), ("!selected", PANEL_2)])
    s.configure("TCombobox", foreground=FG, background=PANEL_2, arrowcolor=FG)
    s.map("TCombobox", fieldbackground=[("readonly", PANEL_2)], foreground=[("readonly", FG)])
    root.option_add("*TCombobox*Listbox.background", PANEL_2)
    root.option_add("*TCombobox*Listbox.foreground", FG)
    root.option_add("*TCombobox*Listbox.selectBackground", "#3b4252")
    s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=FG, rowheight=22, borderwidth=0)
    s.map("Treeview", background=[("selected", "#2f4a6b")], foreground=[("selected", "#ffffff")])
    s.configure("Treeview.Heading", background=PANEL_2, foreground=MUTED, relief="flat", padding=(4, 4))
    s.map("Treeview.Heading", background=[("active", "#353a41")])
    s.configure("TPanedwindow", background=BG)
    s.configure("Vertical.TScrollbar", background=PANEL_2, troughcolor=PANEL, arrowcolor=MUTED)
    s.configure("Horizontal.TScrollbar", background=PANEL_2, troughcolor=PANEL, arrowcolor=MUTED)


def make_tree(master, columns: list[tuple[str, str]]) -> ttk.Treeview:
    tree = ttk.Treeview(master, columns=[key for key, _ in columns], show="headings", selectmode="browse")
    configure_tree(tree, columns)
    tree.tag_configure("muted", foreground=MUTED)
    tree.tag_configure("summary", foreground="#7c8088", font=("TkDefaultFont", 9, "italic"))
    tree.tag_configure("odd", background="#262a30")
    for kind in TINTED_KINDS:
        tree.tag_configure(f"k:{kind}", foreground=color_hex(tui.KIND_STYLE.get(kind, ""), FG))
    return tree


def configure_tree(tree: ttk.Treeview, columns: list[tuple[str, str]]) -> None:
    tree.configure(columns=[key for key, _ in columns])
    for key, label in columns:
        anchor = "e" if label in RIGHT else "w"
        tree.heading(key, text=label, anchor=anchor)
        stretch = label in ("What's inside", "Note")
        tree.column(key, width=COLUMN_WIDTHS.get(label, 80), minwidth=40, anchor=anchor, stretch=stretch)


def row_tags(kind: str, muted: bool, index: int) -> list[str]:
    tags = []
    if kind in TINTED_KINDS:
        tags.append(f"k:{kind}")
    elif muted or kind in ("compositor", "kernel", "system", "external"):
        tags.append("muted")
    if index % 2:
        tags.append("odd")
    return tags


def plain(cell) -> str:
    return cell.plain if isinstance(cell, Text) else str(cell)


# ---------------------------------------------------------------------------------------------- live window

class LiveView(ttk.Frame):
    def __init__(self, root: tk.Tk, gpu_index: int | None, interval: float, host: bool, system: bool,
                 vllm_endpoints=None) -> None:
        super().__init__(root)
        self.root = root
        self.mono, self.big = fonts()
        self.host, self.system, self.vllm_endpoints = host, system, vllm_endpoints
        self.gpu_index, self.interval = gpu_index, interval
        self.q: queue.Queue = queue.Queue()
        self.generation = 0
        self.poller: Poller | None = None
        self.shim: Headless | None = None
        self.record_file = None
        self.record_path = ""
        self.recorded = 0
        self.last_took = 0.0
        self._resize_job = None
        self._chart_layout: tuple = ()
        self.charts: list[list[Chart]] = []
        self.show_all = tk.BooleanVar(value=False)
        self.slim = tk.BooleanVar(value=False)
        self.paused = tk.BooleanVar(value=False)
        self._build()
        self._bind_keys()
        self.start()
        self.after(100, self.drain)

    # ---------------------------------------------------------------- layout

    def _build(self) -> None:
        bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        bar.pack(fill="x")
        ttk.Label(bar, text="GPU").pack(side="left")
        self.gpu_box = ttk.Combobox(bar, state="readonly", width=40)
        self.gpu_box.pack(side="left", padx=(6, 12))
        self.gpu_box.bind("<<ComboboxSelected>>", self.on_gpu_change)
        self._load_adapters()
        ttk.Label(bar, text="Refresh").pack(side="left")
        self.int_box = ttk.Combobox(bar, state="readonly", width=6, values=("0.5 s", "1 s", "2 s", "5 s"))
        self.int_box.set(f"{self.interval:g} s")
        self.int_box.pack(side="left", padx=(6, 12))
        self.int_box.bind("<<ComboboxSelected>>", self.on_interval_change)
        ttk.Label(bar, text="Charts").pack(side="left")
        self.chart_box = ttk.Combobox(bar, state="readonly", width=14)
        self.chart_box.pack(side="left", padx=(6, 12))
        self.chart_box.bind("<<ComboboxSelected>>", self.on_chart_change)
        ttk.Checkbutton(bar, text="All processes", variable=self.show_all, command=self.on_toggle_all).pack(side="left")
        ttk.Checkbutton(bar, text="Slim", variable=self.slim, command=self.on_toggle_slim).pack(side="left", padx=8)
        ttk.Checkbutton(bar, text="Pause", variable=self.paused, command=self.on_pause).pack(side="left")
        ttk.Button(bar, text="Help", command=self.show_help).pack(side="right")
        self.rec_btn = ttk.Button(bar, text="● Record", command=self.toggle_record)
        self.rec_btn.pack(side="right", padx=6)
        self._build_menu()

        self.status = ttk.Label(self, text="Sampling GPU counters…", style="Status.TLabel", anchor="w")
        self.status.pack(fill="x", side="bottom")

        self.panes = panes = ttk.PanedWindow(self, orient="vertical")
        panes.pack(fill="both", expand=True, padx=10, pady=(4, 6))
        self.dash = ScrollFrame(panes)
        panes.add(self.dash, weight=0)
        self._sash_set = False
        top = self.dash.inner
        self.device_title = ttk.Label(top, text="Full diagnostics", style="Title.TLabel")
        self.device_title.pack(anchor="w")
        self.device = RichView(top, self.mono, auto_height=True, height=4)
        self.device.pack(fill="x")
        self.system_title = ttk.Label(top, text="System", style="Title.TLabel")
        self.system_view = RichView(top, self.mono, auto_height=True, height=2)
        if self.system:
            self.system_title.pack(anchor="w", pady=(6, 0))
            self.system_view.pack(fill="x")
        self.charts_frame = ttk.Frame(top)
        self.charts_frame.pack(fill="x", pady=(6, 0))
        self.chart_note = ttk.Label(top, text="", style="Muted.TLabel")
        self.chart_note.pack(anchor="w")

        middle = ttk.Frame(panes, style="Panel.TFrame")
        self.tree = make_tree(middle, [])
        ysb = ttk.Scrollbar(middle, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_select)
        panes.add(middle, weight=3)

        bottom = ttk.Frame(panes, style="Panel.TFrame")
        self.insp_title = ttk.Label(bottom, text="Inspector", style="Panel.TLabel", font=(self.big.actual("family"), 10, "bold"))
        self.insp_title.pack(anchor="w", padx=8, pady=(6, 0))
        isb = ttk.Scrollbar(bottom, orient="vertical")
        self.insp = RichView(bottom, self.mono, height=10, yscrollcommand=isb.set)
        isb.configure(command=self.insp.yview)
        isb.pack(side="right", fill="y")
        self.insp.pack(fill="both", expand=True)
        panes.add(bottom, weight=2)
        self.bind("<Configure>", self._on_resize)

    def _build_menu(self) -> None:
        opts = {"bg": PANEL_2, "fg": FG, "activebackground": "#2f4a6b", "activeforeground": "#ffffff",
                "selectcolor": ACCENT, "tearoff": False, "bd": 0}
        menubar = tk.Menu(self.root, **{k: v for k, v in opts.items() if k != "selectcolor"})
        file = tk.Menu(menubar, **opts)
        file.add_command(label="Export JSON snapshot…", accelerator="Ctrl+S", command=self.export_json)
        file.add_command(label="Copy text report", command=self.copy_report)
        file.add_separator()
        file.add_command(label="Record session…", command=self.toggle_record)
        file.add_command(label="Open recording…", accelerator="Ctrl+O", command=self.open_recording)
        if sys.platform == "win32" and not _is_admin():
            file.add_separator()
            file.add_command(label="Run as administrator", command=self.relaunch_admin)
        file.add_separator()
        file.add_command(label="Quit", command=lambda: self.root.event_generate("<<Quit>>"))
        view = tk.Menu(menubar, **opts)
        view.add_checkbutton(label="All processes", accelerator="Ctrl+A", variable=self.show_all,
                             command=self.on_toggle_all)
        view.add_checkbutton(label="Slim monitoring", accelerator="Ctrl+M", variable=self.slim,
                             command=self.on_toggle_slim)
        view.add_checkbutton(label="Pause", accelerator="Ctrl+P", variable=self.paused, command=self.on_pause)
        helpm = tk.Menu(menubar, **opts)
        helpm.add_command(label="What can be known about GPU memory?", accelerator="F1", command=self.show_help)
        helpm.add_command(label="About", command=lambda: messagebox.showinfo(
            "gputaskman", f"gputaskman v{__version__} with a graphical front end.\n"
            "GPU logic by Scott Hanselman and contributors (MIT).\nhttps://github.com/shanselman/gputaskman",
            parent=self.root))
        menubar.add_cascade(label="File", menu=file)
        menubar.add_cascade(label="View", menu=view)
        menubar.add_cascade(label="Help", menu=helpm)
        self.root.configure(menu=menubar)
        self.file_menu = file

    def _bind_keys(self) -> None:
        r = self.root
        r.bind("<F1>", lambda _e: self.show_help())
        r.bind("<Control-s>", lambda _e: self.export_json())
        r.bind("<Control-o>", lambda _e: self.open_recording())
        r.bind("<Control-p>", lambda _e: (self.paused.set(not self.paused.get()), self.on_pause()))
        r.bind("<Control-a>", lambda _e: (self.show_all.set(not self.show_all.get()), self.on_toggle_all()))
        r.bind("<Control-m>", lambda _e: (self.slim.set(not self.slim.get()), self.on_toggle_slim()))

    def _load_adapters(self) -> None:
        try:
            self.adapters = tui.ordered_adapters(tui.enumerate_adapters())
        except Exception:
            self.adapters = []
        labels = [f"{i}: {a.name} ({a.vendor}, {gb(a.dedicated_vram)})" for i, a in enumerate(self.adapters)]
        values = (["All GPUs"] if len(labels) != 1 else []) + labels
        self.gpu_box.configure(values=values or ["0: default"])
        if self.gpu_index is None or not labels:
            self.gpu_box.current(0)
        else:
            self.gpu_box.current(min(self.gpu_index, len(labels) - 1) + (len(values) - len(labels)))

    # ---------------------------------------------------------------- polling

    def start(self) -> None:
        if self.poller is not None:
            self.poller.stop()
        self.generation += 1
        self.shim = Headless(gpu_index=self.gpu_index, interval=self.interval, host=self.host, system=self.system,
                             vllm_endpoints=self.vllm_endpoints)
        self.shim.show_all, self.shim.monitoring = self.show_all.get(), self.slim.get()
        self.shim.paused = self.paused.get()
        self._chart_layout = ()
        self._sync_columns()
        self.poller = Poller(self.shim, self.q, self.generation)
        self.poller.paused = self.paused.get()
        self.poller.start()

    def drain(self) -> None:
        latest = None
        try:
            while True:
                gen, kind, payload = self.q.get_nowait()
                if gen != self.generation:
                    continue  # from a GPU selection we switched away from
                if kind == "error":
                    self.status.configure(text="⚠ " + payload, foreground=RED)
                else:
                    latest = payload
        except queue.Empty:
            pass
        if latest is not None:
            try:
                self.apply(*latest)
            except Exception as error:  # a rendering bug must not kill the window
                self.status.configure(text=f"⚠ UI error: {type(error).__name__}: {error}", foreground=RED)
        self.after(100, self.drain)

    def on_gpu_change(self, _e=None) -> None:
        index = self.gpu_box.current()
        offset = len(self.gpu_box.cget("values")) - len(self.adapters)
        self.gpu_index = None if index < offset else index - offset
        self.tree.delete(*self.tree.get_children())
        self.status.configure(text="Sampling GPU counters…", foreground=MUTED)
        self.start()

    def on_interval_change(self, _e=None) -> None:
        self.interval = float(self.int_box.get().split()[0])
        if self.shim:
            self.shim.interval = self.interval

    def on_chart_change(self, _e=None) -> None:
        if not self.shim:
            return
        label = self.chart_box.get()
        options = dict((str(name), value) for name, value in self.shim.fakes["#chart-mode"].options)
        self.shim.chart_idx = options.get(label, -1)
        self.render_charts()

    def on_toggle_all(self) -> None:
        if self.shim:
            self.shim.show_all = self.show_all.get()
            self._render(table=True)

    def on_toggle_slim(self) -> None:
        if self.shim:
            self.shim.monitoring = self.slim.get()
            self._render(dashboard=True)

    def on_pause(self) -> None:
        if self.poller:
            self.poller.paused = self.paused.get()
        if self.shim:
            self.shim.paused = self.paused.get()
            self._render(dashboard=True)

    def close(self) -> None:
        if self.poller:
            self.poller.stop()
            self.poller.join(timeout=2.0)
        self._stop_recording()

    # ---------------------------------------------------------------- rendering

    def _columns_wide(self) -> int:
        return self.device.columns()

    def _render(self, dashboard: bool = False, table: bool = False, inspector: bool = False) -> None:
        shim = self.shim
        if shim is None or shim.snap is None:
            return
        shim.columns_wide = self._columns_wide()
        with capture():
            if dashboard:
                shim.render_dashboard()
            if table:
                shim.render_table(shim.snap)
            if inspector:
                shim.render_inspector()
        if dashboard:
            self.draw_dashboard()
        if table:
            self.draw_table()
        if inspector:
            self.draw_inspector()

    def apply(self, snapshots, host, took: float) -> None:
        shim = self.shim
        shim.columns_wide = self._columns_wide()
        with capture():
            shim.apply_all(snapshots, host)
        self.last_took = took
        self._record(snapshots, host)
        self.draw_dashboard()
        self.draw_table()
        self.draw_inspector()
        self.update_status()

    def draw_dashboard(self) -> None:
        shim = self.shim
        device = shim.fakes["#device"]
        self.device_title.configure(text=device.border_title or "GPU")
        self.device.show(device.content, device.tokens)
        if self.system:
            system = shim.fakes["#system"]
            self.system_title.configure(text=system.border_title or "System")
            self.system_view.show(system.content, system.tokens)
        options = [str(name) for name, _ in shim.fakes["#chart-mode"].options]
        if options and tuple(self.chart_box.cget("values")) != tuple(options):
            self.chart_box.configure(values=options)
        current = next((str(n) for n, v in shim.fakes["#chart-mode"].options if v == shim.chart_idx), "All charts")
        self.chart_box.set(current)
        self.render_charts()
        if not self._sash_set:
            self.after_idle(self._fit_dashboard)

    def _fit_dashboard(self) -> None:
        self.update_idletasks()
        want = self.dash.inner.winfo_reqheight() + 4
        room = int(self.panes.winfo_height() * 0.5)
        if room > 100:
            self.panes.sashpos(0, min(want, room))
            self._sash_set = True

    def render_charts(self) -> None:
        shim = self.shim
        snaps = shim.snapshots
        if not snaps:
            return
        indices = list(shim.available_charts) if shim.chart_idx == -1 else [shim.chart_idx]
        layout = (len(snaps), tuple(indices))
        if layout != self._chart_layout:
            for child in self.charts_frame.winfo_children():
                child.destroy()
            self.charts = []
            cols = 1 if len(indices) == 1 else (len(indices) if len(snaps) > 1 else 4)
            row = 0
            for g in range(len(snaps)):
                if len(snaps) > 1:
                    ttk.Label(self.charts_frame, text=f"GPU {g}", style="Title.TLabel").grid(
                        row=row, column=0, sticky="w", padx=3)
                    row += 1
                charts = []
                for n, _ in enumerate(indices):
                    ch = Chart(self.charts_frame, height=(60 if len(snaps) > 1 else 74) if len(indices) > 1 else 120)
                    ch.grid(row=row + n // cols, column=n % cols, sticky="nsew", padx=3, pady=3)
                    charts.append(ch)
                row += (len(indices) + cols - 1) // cols
                self.charts.append(charts)
            for c in range(8):
                self.charts_frame.columnconfigure(c, weight=1 if c < cols else 0, uniform="charts" if c < cols else "")
            self._chart_layout = layout
            self._sash_set = False
        notes = []
        try:
            for g, snap in enumerate(snaps):
                shim._use_history(g)
                clock = shim._clock_kind(snap)
                for chart, index in zip(self.charts[g], indices):
                    values, scale, unit, color = shim.chart_series(index, snap.nv)
                    name = shim.CHARTS[index]
                    title = f"{clock} clock" if name == "SM clock" else name
                    current = values[-1] if values else None
                    chart.set(values, scale, title, unit, color, tui.format_metric(current, ".0f", unit))
                note = shim.chart_note(g, snap)
                notes.append(f"GPU {g}: {note}" if len(snaps) > 1 else note)
        finally:
            shim.snap = snaps[0]
            shim._use_history(0)
        self.chart_note.configure(text="   ".join(notes))

    def _sync_columns(self) -> None:
        table = self.shim.fakes["#procs"]
        columns = list(table.columns.items())
        if list(self.tree.cget("columns")) != [key for key, _ in columns]:
            self.tree.delete(*self.tree.get_children())
            configure_tree(self.tree, columns)

    def draw_table(self) -> None:
        shim = self.shim
        table = shim.fakes["#procs"]
        self._sync_columns()
        keys = list(table.columns)
        labels = list(table.columns.values())
        kind_at = labels.index("Kind") if "Kind" in labels else None
        shared_at = labels.index("Shared") if "Shared" in labels else None
        wanted = [key for key, _ in table.rows]
        existing = set(self.tree.get_children())
        for iid in existing - set(wanted):
            self.tree.delete(iid)
        for index, (key, cells) in enumerate(table.rows):
            values = [plain(c) for c in cells][:len(keys)]
            if shared_at is not None and shared_at < len(cells) and isinstance(cells[shared_at], Text) \
                    and "red" in str(cells[shared_at].style):
                values[shared_at] = "⚠ " + values[shared_at]  # the TUI's bold red: spill under VRAM pressure
            if key.startswith("~summary"):
                tags = ["summary"]
            else:
                kind = plain(cells[kind_at]) if kind_at is not None else ""
                muted = isinstance(cells[0], Text) and "grey" in str(cells[0].style)
                tags = row_tags(kind, muted, index)
            if key in existing:
                self.tree.item(key, values=values, tags=tags)
            else:
                self.tree.insert("", "end", iid=key, values=values, tags=tags)
            self.tree.move(key, "", index)
        active = shim.sorts[shim.sort_idx][0]
        for key, label in table.columns.items():
            sort = SORT_FOR_COLUMN.get(label)
            sortable = sort in [name for name, _ in shim.sorts]
            self.tree.heading(key, text=label + (" ▼" if sort == active else ""),
                              command=(lambda s=sort: self.on_sort(s)) if sortable else "")
        if shim.selected_key in wanted and self.tree.selection() != (shim.selected_key,):
            self.tree.selection_set(shim.selected_key)
            self.tree.see(shim.selected_key)

    def draw_inspector(self) -> None:
        panel = self.shim.fakes["#inspector"]
        title = panel.border_title or "Inspector"
        row = self.shim._row_snapshots.get(self.shim.selected_key) if self.shim.selected_key else None
        kind = title.rsplit(" - ", 1)[-1] if row else ""
        self.insp_title.configure(text=title, foreground=color_hex(tui.KIND_STYLE.get(kind, ""), FG))
        self.insp.show(panel.content, panel.tokens)

    def on_sort(self, name: str) -> None:
        shim = self.shim
        names = [n for n, _ in shim.sorts]
        if name in names:
            shim.sort_idx = names.index(name)
            self._render(table=True)

    def on_select(self, _e=None) -> None:
        sel = self.tree.selection()
        if not sel or not self.shim or sel[0] == self.shim.selected_key:
            return
        if sel[0].startswith("~summary"):
            return
        self.shim.selected_key = sel[0]
        self._render(inspector=True)
        self.insp.yview_moveto(0)

    def _on_resize(self, _e=None) -> None:
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(150, lambda: self._render(dashboard=True, inspector=True))

    def update_status(self) -> None:
        s = self.shim.snap
        table = self.shim.fakes["#procs"]
        rows = sum(1 for key, _ in table.rows if not key.startswith("~summary"))
        total = sum(len(snap.procs) for snap in self.shim.snapshots)
        host = f"  ·  Windows host: {s.host_status}" if s.host_status else ""
        rec = f"  ·  ● recording {self.recorded} → {self.record_path}" if self.record_file else ""
        self.status.configure(
            foreground=RED if self.record_file else MUTED,
            text=f"Updated {time.strftime('%H:%M:%S', time.localtime(s.taken))}  ·  sample {self.last_took * 1000:.0f} ms  ·  "
                 f"backend {s.backend}{host}  ·  {rows} of {total} processes  ·  {table.border_subtitle}{rec}  ·  "
                 f"gputaskman v{__version__}  ·  F1 help")

    # ---------------------------------------------------------------- actions

    def _selected_snapshot(self):
        shim = self.shim
        return shim._row_snapshots.get(shim.selected_key, shim.snap) if shim else None

    def export_json(self) -> None:
        snap = self._selected_snapshot()
        if snap is None:
            return
        gpu = ""
        if len(self.shim.snapshots) > 1:
            gpu = f"-gpu{self.shim.snapshots.index(snap)}"
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save snapshot", defaultextension=".json",
            initialfile=time.strftime(f"gputaskman-%Y%m%d-%H%M%S{gpu}.json"), filetypes=[("JSON", "*.json")])
        if path:
            data = to_json_dict(snap, self.shim.host_sample, self.shim.host_error)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, default=str)
            self.status.configure(text=f"Snapshot saved to {path} (compare two with: gputaskman diff A.json B.json)",
                                  foreground=GREEN)

    def copy_report(self) -> None:
        if not self.shim or not self.shim.snapshots:
            return
        snaps = self.shim.snapshots
        text = "\n\n".join((f"GPU {i}\n" if len(snaps) > 1 else "") + to_text(s) for i, s in enumerate(snaps))
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.status.configure(text="Text report copied to the clipboard.", foreground=GREEN)

    def toggle_record(self) -> None:
        if self.record_file:
            self._stop_recording()
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Record session (JSON Lines, appended)", defaultextension=".jsonl",
            initialfile=time.strftime("gputaskman-%Y%m%d-%H%M%S.jsonl"), filetypes=[("JSON Lines", "*.jsonl")])
        if not path:
            return
        from .record import append_to

        self.record_file = append_to(path)
        self.record_path, self.recorded = path, 0
        self.rec_btn.configure(text="■ Stop recording", style="Accent.TButton")
        self.file_menu.entryconfigure(3, label="Stop recording")

    def _record(self, snapshots, host) -> None:
        """One --json object per GPU per sample, exactly what `gputaskman record` writes."""
        if not self.record_file:
            return
        error = self.shim.host_error if host is None else None
        try:
            for snap in snapshots:
                line = json.dumps(to_json_dict(snap, host, error), default=str, separators=(",", ":"))
                self.record_file.write(line + "\n")
            self.record_file.flush()
            self.recorded += 1
        except OSError as err:
            self._stop_recording()
            messagebox.showerror("gputaskman", f"Recording stopped: {err}", parent=self.root)

    def _stop_recording(self) -> None:
        if self.record_file:
            self.record_file.close()
            self.status.configure(text=f"Recording saved: {self.record_path} ({self.recorded} samples). "
                                       "Open it with 'Open recording…'.", foreground=GREEN)
        self.record_file = None
        if hasattr(self, "rec_btn"):
            self.rec_btn.configure(text="● Record", style="TButton")
            self.file_menu.entryconfigure(3, label="Record session…")

    def open_recording(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Open a gputaskman recording",
                                          filetypes=[("JSON Lines", "*.jsonl"), ("All files", "*.*")])
        if path:
            open_replay(self.root, path)

    def relaunch_admin(self) -> None:
        import ctypes

        if getattr(sys, "frozen", False):
            exe, params = sys.executable, ""
        else:
            exe = sys.executable.replace("python.exe", "pythonw.exe")
            params = "-m gputaskman.gui"
        if self.gpu_index is not None:
            params += f" --gpu {self.gpu_index}"
        params += f" --interval {self.interval:g}" + ("" if self.host else " --no-host") + \
            ("" if self.system else " --no-system")
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, None, 1)
        if rc > 32:
            self.root.event_generate("<<Quit>>")
        else:
            messagebox.showwarning("gputaskman", "Elevation was cancelled or failed.", parent=self.root)

    def show_help(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("What can be known about GPU memory?")
        win.geometry("980x720")
        win.configure(bg=BG)
        sb = ttk.Scrollbar(win, orient="vertical")
        view = RichView(win, self.mono, yscrollcommand=sb.set, wrap="word")
        sb.configure(command=view.yview)
        sb.pack(side="right", fill="y")
        view.pack(fill="both", expand=True)
        keys = ("GUI: click VRAM, GPU%, Shared, Paged, Process, RAM or CPU% to sort · Ctrl+A all processes · "
                "Ctrl+M slim · Ctrl+P pause · Ctrl+S export JSON · Ctrl+O open recording · F1 this help\n\n")
        win.update_idletasks()
        view.show(_help_renderable(keys), width=110, keep_scroll=False)
        win.bind("<Escape>", lambda _e: win.destroy())


def _help_renderable(keys: str):
    from rich.console import Group

    return Group(Text(keys, style="bold green"), Markdown(tui.HELP_MD, code_theme="monokai"))


# ---------------------------------------------------------------------------------------------- replay

class ReplayView(ttk.Frame):
    """Offline playback of a `gputaskman record` file, driven by replay.Playback like `gputaskman replay`."""

    def __init__(self, master: tk.Misc, recording) -> None:
        super().__init__(master)
        from . import replay

        self.replay = replay
        self.recording = recording
        self.playback = replay.Playback(recording.count, recording.taken, timed=recording.timed)
        self.mono, _ = fonts()
        self.notice = ""
        self._after = None
        self._gpus = sorted({str(f.get("gpu")) for f in recording.frames}) or ["None"]
        self.memory = [self._number(f.get("vram_used")) for f in recording.frames]
        self._build()
        self.refresh()

    @staticmethod
    def _number(value) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) \
            and math.isfinite(value) else None

    def _build(self) -> None:
        bar = ttk.Frame(self, padding=(10, 8, 10, 4))
        bar.pack(fill="x")
        for text, command, tip in (("⏮", self.playback.first, "Home"), ("◀", lambda: self.playback.step(-1), "←"),
                                   ("▶ / ⏸", self.playback.toggle, "Space"), ("▶", lambda: self.playback.step(1), "→"),
                                   ("⏭", self.playback.last, "End")):
            ttk.Button(bar, text=text, width=6 if len(text) > 2 else 3,
                       command=lambda c=command: self.move(c)).pack(side="left", padx=(0, 4))
        ttk.Label(bar, text="Speed").pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="−", width=3, command=lambda: self.move(self.playback.slower)).pack(side="left")
        self.speed = ttk.Label(bar, text="1.0x", width=5, anchor="center")
        self.speed.pack(side="left")
        ttk.Button(bar, text="+", width=3, command=lambda: self.move(self.playback.faster)).pack(side="left")
        ttk.Button(bar, text="Peak GPU memory", command=self.peak).pack(side="left", padx=(12, 4))
        ttk.Button(bar, text="Restart", command=lambda: self.move(self.playback.restart)).pack(side="left")

        ttk.Label(self, text="GPU memory used over the recording · click to jump", style="Title.TLabel").pack(
            anchor="w", padx=10)
        self.timeline = tk.Canvas(self, height=90, bg=PANEL, highlightthickness=0, bd=0, cursor="hand2")
        self.timeline.pack(fill="x", padx=10, pady=(2, 6))
        self.timeline.bind("<Configure>", lambda _e: self.draw_timeline())
        self.timeline.bind("<Button-1>", self.on_seek)
        self.timeline.bind("<B1-Motion>", self.on_seek)

        panes = ttk.PanedWindow(self, orient="vertical")
        panes.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        top = ttk.Frame(panes, style="Panel.TFrame")
        sb = ttk.Scrollbar(top, orient="vertical")
        self.info = RichView(top, self.mono, height=14, yscrollcommand=sb.set)
        sb.configure(command=self.info.yview)
        sb.pack(side="right", fill="y")
        self.info.pack(fill="both", expand=True)
        panes.add(top, weight=2)
        middle = ttk.Frame(panes, style="Panel.TFrame")
        columns = [(name, name) for name in ("PID", "Process", "Kind", "VRAM", "Shared", "Paged", "GPU%", "Note")]
        self.tree = make_tree(middle, columns)
        ysb = ttk.Scrollbar(middle, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=ysb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        ysb.pack(side="right", fill="y")
        panes.add(middle, weight=3)

        top_level = self.winfo_toplevel()
        for seq, command in (("<space>", self.playback.toggle), ("<Right>", lambda: self.playback.step(1)),
                             ("<Left>", lambda: self.playback.step(-1)), ("<Home>", self.playback.first),
                             ("<End>", self.playback.last), ("<plus>", self.playback.faster),
                             ("<KP_Add>", self.playback.faster), ("<minus>", self.playback.slower),
                             ("<KP_Subtract>", self.playback.slower), ("r", self.playback.restart)):
            top_level.bind(seq, lambda _e, c=command: self.move(c))
        top_level.bind("p", lambda _e: self.peak())

    def move(self, action) -> None:
        self.notice = ""
        action()
        self.refresh()

    def peak(self) -> None:
        target = self.replay.peak_memory_index(self.recording.frames, self.playback.index)
        if target is None:
            untimed = self._number(self.recording.frames[self.playback.index].get("taken")) is None
            self.notice = self.replay._NO_TIME if untimed else self.replay._NO_PEAK
        else:
            self.notice = ""
            self.playback.pause_at(target)
        self.refresh()

    def on_seek(self, event) -> None:
        w = max(self.timeline.winfo_width() - 16, 1)
        index = round((event.x - 8) / w * (self.playback.count - 1)) if self.playback.count > 1 else 0
        index = min(max(index, 0), self.playback.count - 1)
        if index != self.playback.index:
            self.notice = ""
            self.playback.pause_at(index)
            self.refresh()

    def refresh(self) -> None:
        index = self.playback.index
        try:
            snapshot = self.recording.snapshot(index)
            text = self.replay.describe(self.recording, self.playback, snapshot, width=40, notice=self.notice)
            rows = self.replay.process_rows(snapshot)[0]
        except Exception as error:  # one unreadable snapshot must not end the replay
            self.playback.playing = False
            text = f"Cannot show snapshot {index + 1}: {error or type(error).__name__}"
            rows = []
        lines = text.splitlines()
        if lines and lines[-1].startswith("Space:"):  # the TUI's key line; this window has buttons
            lines = lines[:-2] if len(lines) > 1 and not lines[-2] else lines[:-1]
        self.info.show(Text("\n".join(lines[1:]) if lines and lines[0] == "GPU Session Replay" else "\n".join(lines)),
                       keep_scroll=False)
        self.speed.configure(text=f"{self.playback.speed:.1f}x")
        self.tree.delete(*self.tree.get_children())
        for n, row in enumerate(rows):
            self.tree.insert("", "end", iid=str(n), values=row, tags=row_tags(row[2], row[0].startswith(("W:", "H:")), n))
        self.draw_timeline()
        self._arm()

    def draw_timeline(self) -> None:
        c = self.timeline
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 20:
            return
        x0, x1, y0, y1 = 8, w - 8, 8, h - 8
        c.create_line(x0, y1, x1, y1, fill=GRID)
        values = self.memory
        top = max((v for v in values if v is not None), default=0) or 1
        colors = ("#60a5fa", "#4ade80", "#fb923c", "#e879f9")
        frames = self.recording.frames
        for n, gpu in enumerate(self._gpus):
            series = [v if str(frames[i].get("gpu")) == gpu else None for i, v in enumerate(values)]
            draw_series(c, series, len(values), top, x0, x1, y0, y1, colors[n % len(colors)])
        if len(self._gpus) > 1:
            for n, gpu in enumerate(self._gpus):
                c.create_text(x1 - 70 * n, y0, anchor="ne", text=f"GPU {gpu}", fill=colors[n % len(colors)])
        x = x0 + (x1 - x0) * (self.playback.index / max(self.playback.count - 1, 1))
        c.create_line(x, y0 - 4, x, y1 + 4, fill="#ffffff", width=2)
        c.create_text(x0, y0, anchor="nw", text=f"peak {gb(top)}" if top > 1 else "no recorded GPU memory",
                      fill=MUTED)

    def _arm(self) -> None:
        if self._after:
            self.after_cancel(self._after)
            self._after = None
        delay = self.playback.delay()
        if delay is not None:
            self._after = self.after(max(1, int(delay * 1000)), self._tick)

    def _tick(self) -> None:
        self._after = None
        self.notice = ""
        self.playback.advance()
        self.refresh()

    def close(self) -> None:
        if self._after:
            self.after_cancel(self._after)
            self._after = None
        self.recording.close()


def open_replay(master: tk.Misc | None, path: str) -> ReplayView | None:
    from .replay import RecordingError, load_recording

    try:
        recording = load_recording(path)
    except RecordingError as error:
        messagebox.showerror("gputaskman replay", str(error), parent=master)
        return None
    window = tk.Toplevel(master) if master is not None else tk.Tk()
    window.title(f"gputaskman replay - {path}")
    window.geometry("1180x800")
    window.configure(bg=BG)
    if master is None:
        apply_style(window)
    view = ReplayView(window, recording)
    view.pack(fill="both", expand=True)

    def on_close() -> None:
        view.close()
        window.destroy()

    window.protocol("WM_DELETE_WINDOW", on_close)
    return view


# ---------------------------------------------------------------------------------------------- entry

def _is_admin() -> bool:
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _dpi_aware() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # crisp text on scaled displays
    except Exception:
        pass


def build_live(root: tk.Tk, gpu_index: int | None = None, interval: float = 1.0, host: bool = True,
               system: bool = True, vllm_endpoints=None) -> LiveView:
    root.title("gputaskman - GPU Task Manager")
    root.geometry("1380x920")
    root.minsize(960, 640)
    root.configure(bg=BG)
    apply_style(root)
    view = LiveView(root, gpu_index, interval, host, system, vllm_endpoints)
    view.pack(fill="both", expand=True)

    def on_close(_e=None) -> None:
        view.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.bind("<<Quit>>", on_close)
    return view


def main(argv: list[str] | None = None) -> None:
    from .cli import _add_vllm_endpoint_arg, _vllm_endpoint_sampler

    ap = argparse.ArgumentParser(prog="gputaskman-gui", description="Graphical GPU task manager (gputaskman).")
    ap.add_argument("--gpu", type=int, default=None, help="GPU index (default: all GPUs)")
    ap.add_argument("-i", "--interval", type=float, default=1.0, help="refresh seconds (default 1)")
    ap.add_argument("--no-host", action="store_true", help="WSL: don't read Windows host GPU counters")
    ap.add_argument("--no-system", action="store_true", help="don't sample system RAM/CPU")
    ap.add_argument("--replay", metavar="FILE", help="open a `gputaskman record` file instead of monitoring live")
    _add_vllm_endpoint_arg(ap)
    args = ap.parse_args(argv)
    if (args.gpu is not None and args.gpu < 0) or not math.isfinite(args.interval) or args.interval <= 0:
        ap.error("--gpu must be >= 0 and --interval > 0")
    endpoints = _vllm_endpoint_sampler(ap, args.vllm_endpoint)
    _dpi_aware()
    if args.replay:
        view = open_replay(None, args.replay)
        if view is not None:
            view.mainloop()
        return
    root = tk.Tk()
    build_live(root, gpu_index=args.gpu, interval=args.interval, host=not args.no_host, system=not args.no_system,
               vllm_endpoints=endpoints)
    root.mainloop()


if __name__ == "__main__":
    main()
