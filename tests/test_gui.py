"""GUI tests: the headless TUI adapter (no display needed), the tkinter window and the replay window.

The GUI runs app.GpuTaskManager's own render methods with fake widgets. These tests fail when an upstream
change breaks that contract (a renamed widget id, attribute or render method), so the automatic sync
workflow refuses to publish a GUI that would break. Window tests are skipped without a display
(CI runs them under xvfb-run on Linux).
"""

from __future__ import annotations

import json
import os
import sys
import time
import unittest
from collections import defaultdict
from unittest.mock import patch

try:
    import tkinter as tk
except ImportError:  # pragma: no cover - Python built without Tk
    tk = None

from gputaskman.collector import ProcRow, Snapshot
from gputaskman.dxgi import Adapter
from gputaskman.gguf import GgufInfo
from gputaskman.llm import LlmView, Segment, ServerInfo
from gputaskman.pdh import ProcGpu
from gputaskman.procinfo import MappedModel, ProcDetail
from gputaskman.host import HostProc, HostSample
from gputaskman.report import to_dict, to_json_dict
from gputaskman.telemetry import DeviceTelemetry

G, M = 1 << 30, 1 << 20
ADAPTER = Adapter(luid=1, name="NVIDIA GeForce RTX 4080 SUPER", vendor_id=0x10DE, dedicated_vram=16 * G,
                  shared_system=32 * G, software=False)


def _gpu(dedicated: float, shared: float = 0, committed: float = 0, engines: dict | None = None) -> ProcGpu:
    g = ProcGpu(dedicated=dedicated, shared=shared, committed=committed or dedicated + shared)
    g.engines = defaultdict(float, engines or {})
    return g


def make_snapshot() -> Snapshot:
    gguf = GgufInfo(path="C:/models/qwen3-14b-q4_k_m.gguf", file_size=int(8.4 * G), version=3,
                    metadata={"general.architecture": "qwen3", "general.basename": "Qwen3",
                              "qwen3.block_count": 40, "qwen3.context_length": 40960},
                    n_params=14_800_000_000, tensor_bytes=int(8.4 * G))
    mapped = MappedModel(path=gguf.path, size=int(8.4 * G), resident=int(2 * G), gguf=True,
                         sources=["mapped", "api"], store_name="qwen3:14b", kind="LLM")
    llm = LlmView(models=[gguf], files=[mapped],
                  segments=[Segment("weights", int(8.1 * G), "weights", True), Segment("KV cache", int(1.25 * G), "kv"),
                            Segment("compute", int(0.4 * G), "compute", True)],
                  server=ServerInfo(kind="ollama", url="http://127.0.0.1:11434"),
                  notes=["KV cache estimated from n_ctx 8192."])
    rows = [
        ProcRow(4120, "llama-server.exe", "LLM", _gpu(9.95 * G, 120 * M, engines={"3d": 60, "copy": 4}),
                ProcDetail(4120, "llama-server.exe", runtimes=["CUDA", "ggml"], cmdline=["llama-server.exe", "-m", gguf.path],
                           ports=[11434]), llm=llm),
        ProcRow(880, "dwm.exe", "compositor", _gpu(410 * M, engines={"3d": 3}), ProcDetail(880, "dwm.exe")),
        ProcRow(15100, "python.exe", "AI", _gpu(2.1 * G, 300 * M, 3 * G, {"compute": 12}),
                ProcDetail(15100, "python.exe", runtimes=["CUDA", "PyTorch"])),
        ProcRow(4, "System", "kernel", _gpu(180 * M), ProcDetail(4, "System", access_denied=True)),
    ]
    nv = DeviceTelemetry(index=0, name=ADAPTER.name, driver_model="WDDM", mem_total=16 * G, util_gpu=60, util_mem=30,
                         temp=62, power_w=180, power_limit_w=320, pstate=2, sm_clock=2400, sm_clock_max=2820,
                         mem_clock=11501, video_clock=1650, pcie_rx_kbs=100_000, pcie_tx_kbs=50_000, pcie_gen=4,
                         pcie_width=16, enc=0, dec=7, compute_cap="8.9")
    return Snapshot(taken=time.time(), adapter=ADAPTER, adapters=[ADAPTER], nv=nv, driver="581.57", cuda="13.0",
                    vram_total=16 * G, vram_used=int(13 * G), shared_used=int(1.2 * G), procs=rows, backend="wddm")


def make_host() -> HostSample:
    procs = [HostProc(4120, "llama-server.exe", 3 * G, None, 35.0), HostProc(880, "dwm.exe", 300 * M, None, 1.5)]
    return HostSample(cpu_pct=30.0, per_core=[10.0, 50.0, 95.0, 5.0], logical=4, physical=2, ram_total=64 * G,
                      ram_used=26 * G, ram_available=30 * G, swap_total=16 * G, swap_used=1 * G, procs=procs)


def _display_available() -> bool:
    if tk is None:
        return False
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return False
    return True


class GuiHeadlessTest(unittest.TestCase):
    """The TUI logic driven without a window: runs everywhere, display or not."""

    def setUp(self) -> None:
        if tk is None:
            self.skipTest("Python built without tkinter")
        from gputaskman import gui

        self.gui = gui
        p = patch.object(gui.tui, "BACKEND", "nvml")
        p.start()
        self.addCleanup(p.stop)

    def apply(self, snapshots, **kwargs):
        shim = self.gui.Headless(gpu_index=None, **kwargs)
        with self.gui.capture() as tokens:
            shim.apply_all(snapshots, make_host() if shim.system else None)
        return shim, tokens

    def test_table_rows_summary_and_inspector(self) -> None:
        shim, tokens = self.apply([make_snapshot()])
        table = shim.fakes["#procs"]
        keys = [key for key, _ in table.rows]
        self.assertEqual(keys[0], "4120")  # sorted by VRAM, largest first
        self.assertTrue(any(k.startswith("~summary") for k in keys))  # unattributed VRAM has its own grey row
        self.assertIn("RAM", table.columns.values())
        self.assertEqual(shim.selected_key, "4120")  # the LLM is auto-selected
        inspector = shim.fakes["#inspector"]
        self.assertIn("llama-server.exe", inspector.border_title)
        self.assertTrue(any(item[0] == "bar" for item in tokens.items))  # the VRAM and model bars became tokens
        self.assertTrue(any(item[0] == "spark" for item in tokens.items))  # the RAM/CPU histories too
        self.assertIsNotNone(shim.fakes["#device"].content)
        self.assertIsNotNone(shim.fakes["#system"].content)

    def test_multi_gpu_and_no_system(self) -> None:
        shim, _ = self.apply([make_snapshot(), make_snapshot()], system=False)
        table = shim.fakes["#procs"]
        self.assertIn("GPU", table.columns)
        self.assertNotIn("RAM", table.columns.values())
        self.assertIn("0:4120", [key for key, _ in table.rows])
        self.assertIn("1:4120", [key for key, _ in table.rows])
        for index, snap in enumerate(shim.snapshots):
            shim._use_history(index)
            for chart in shim.available_charts:
                shim.chart_series(chart, snap.nv)
            self.assertIn("Recent samples", shim.chart_note(index, snap))

    def test_rich_styles_become_colours(self) -> None:
        self.assertEqual(self.gui.color_hex("bold magenta"), "#e879f9")
        self.assertEqual(self.gui.color_hex("", "#123456"), "#123456")
        self.assertTrue(self.gui.color_hex("grey62").startswith("#"))


@unittest.skipUnless(_display_available(), "no display for tkinter")
class GuiWindowTest(unittest.TestCase):
    def setUp(self) -> None:
        from gputaskman import gui

        self.gui = gui
        for p in (patch.object(gui.Poller, "run", lambda self: None),
                  patch.object(gui.LiveView, "drain", lambda self: None),
                  patch.object(gui.tui, "BACKEND", "nvml"),
                  patch.object(gui.tui, "enumerate_adapters", lambda: [ADAPTER])):
            p.start()
            self.addCleanup(p.stop)
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"tkinter cannot open a window here: {error}")
        self.addCleanup(self.root.destroy)
        self.root.withdraw()
        self.view = gui.build_live(self.root, gpu_index=None, interval=1.0)
        self.addCleanup(self.view.close)

    def test_live_window_renders(self) -> None:
        for _ in range(3):  # several samples, so the charts have history
            self.view.apply([make_snapshot()], make_host(), 0.01)
        self.root.update_idletasks()
        rows = self.view.tree.get_children()
        self.assertEqual(rows[0], "4120")
        self.assertIn("weights 8.10 GB", self.view.insp.get("1.0", "end"))
        self.assertIn("RTX 4080 SUPER", self.view.device.get("1.0", "end"))
        self.assertEqual(len(self.view.charts[0]), 8)

    def test_controls_sort_select_and_multi_gpu(self) -> None:
        view = self.view
        view.apply([make_snapshot()], make_host(), 0.01)
        for name, _ in view.shim.sorts:
            view.on_sort(name)
        for var, handler in ((view.show_all, view.on_toggle_all), (view.slim, view.on_toggle_slim),
                             (view.paused, view.on_pause)):
            var.set(True)
            handler()
        view.chart_box.set("GPU")
        view.on_chart_change()
        for key in view.tree.get_children():
            view.tree.selection_set(key)
            view.on_select()
        view.apply([make_snapshot(), make_snapshot()], make_host(), 0.01)
        self.assertIn("GPU", view.tree.cget("columns"))
        self.assertEqual(len(view.charts), 2)

    def test_replay_window(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "session.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                for i in range(5):
                    snap = make_snapshot()
                    snap.taken = 1_800_000_000 + i
                    snap.vram_used = (10 + i % 3) * G
                    fh.write(json.dumps(to_json_dict(snap), default=str) + "\n")
            replay = self.gui.open_replay(self.root, path)
            self.assertIsNotNone(replay)
            replay.move(lambda: replay.playback.step(1))
            replay.peak()
            self.assertEqual(replay.playback.index, 2)  # earliest frame with the highest recorded vram_used
            self.assertEqual(len(replay.tree.get_children()), 4)
            self.assertIn("Snapshot: 3 / 5", replay.info.get("1.0", "end"))
            replay.close()
            replay.winfo_toplevel().destroy()


class GuiDataTest(unittest.TestCase):
    def test_gui_module_imports_and_export_is_serialisable(self) -> None:
        if tk is not None:
            from gputaskman import gui  # noqa: F401  (catches renamed imports even without a display)
        json.dumps(to_dict(make_snapshot()), default=str)


if __name__ == "__main__":
    unittest.main()
