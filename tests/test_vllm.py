from __future__ import annotations

import contextlib
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import psutil
from textual.widgets import Static

from gputaskman.app import GpuTaskManager
from gputaskman.collector import Collector, Snapshot
from gputaskman.llm import (MAX_OFFLOAD_PARAMS, UNAUTHORIZED, ServerInfo, ServerProber, TokenSample, build_view,
                            offload_dict, offload_text, parse_vllm_offload, probe_server, vllm_metrics, vllm_models,
                            vllm_rate_text, vllm_token_counters, vllm_token_rates)
from gputaskman.pdh import AdapterGpu, ProcGpu
from gputaskman.procinfo import MappedModel, ProcDetail, ProcInspector, classify
from gputaskman.report import to_dict, to_text
from gputaskman.record import make_sample
from gputaskman.vllm_endpoints import EndpointSampler, endpoint_mappings

MiB = 1 << 20
LAUNCH = ["vllm", "serve", "org/model"]
# Title/layout fixtures follow vllm-project/vllm at 499a3d1e1e338e3e866c0719cfe1f429e2b0b762:
# utils/system_utils.py:set_process_title, v1/executor/multiproc_executor.py:setup_proc_title_and_log_prefix,
# entrypoints/cli/serve.py:cmd, and entrypoints/launchers/api_server/entry.py:run_server.
# PP and PP/TP suffixes follow multiproc_executor.py at bbeefbde4d0914d96e92674cce4458e0bcce4b22.

# Constructed (not captured from a live server) from vllm/v1/metrics/loggers.py PrometheusStatLogger:
# gauges and counters labelled model_name/engine; prometheus_client adds _total and _created to counters.
METRICS = """\
# HELP vllm:num_requests_running Number of requests in model execution batches.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="org/model"} 3.0
# HELP vllm:num_requests_waiting Number of requests waiting to be processed.
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="org/model"} 0.0
vllm:num_requests_waiting_by_reason{engine="0",model_name="org/model",reason="capacity"} 0.0
# HELP vllm:kv_cache_usage_perc KV-cache usage. 1 means 100 percent usage.
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="org/model"} 0.42
# TYPE vllm:prompt_tokens counter
vllm:prompt_tokens_total{engine="0",model_name="org/model"} 1234.0
vllm:prompt_tokens_created{engine="0",model_name="org/model"} 1.7e+09
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{engine="0",le="0.3",model_name="org/model"} 1.0
vllm:e2e_request_latency_seconds_count{engine="0",model_name="org/model"} 2.0
"""
NO_GAUGES = {"requests_running": None, "requests_waiting": None, "kv_cache_usage": None}


@contextlib.contextmanager
def listener(*, locked=False, redirect=False, metrics=None):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            if self.path == "/metrics" and metrics is not None:
                body = (metrics() if callable(metrics) else metrics).encode()
            else:
                body = json.dumps({"data": [{"id": "org/model", "root": "/not/a/model/file",
                                             "max_model_len": 8192, "size": 999999}]}).encode()
            status = 401 if locked and not self.headers.get("Authorization") else 302 if redirect else 200
            self.send_response(status)
            self.send_header("Content-Length", str(len(body) if status == 200 else 0))
            if redirect:
                self.send_header("Location", "/elsewhere")
            self.end_headers()
            if status == 200:
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server.server_address[1], seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def collector(details, ports):
    c = Collector.__new__(Collector)
    c.adapter, c.adapters = None, []
    c.gpu_index, c.scan_budget, c.host, c.host_status = 0, None, None, ""
    c.nvml = Mock(ok=False)
    c.counters = Mock(host_procs={})
    c.counters.sample.return_value = (
        {0: {10: ProcGpu(dedicated=512 * MiB, shared=0, engines={"compute": 10})}},
        {0: AdapterGpu(dedicated=512 * MiB, shared=0)})
    c.inspector = ProcInspector()
    c.inspector._cache = details
    c.inspector._ports = ports
    c.inspector._ports_time = float("inf")
    c.inspector.needs_scan = Mock(return_value=False)
    c.inspector.prune = Mock()
    c.prober = ServerProber()
    return c


def chain(details, parents):
    nodes = {pid: Mock(pid=pid) for pid in details}
    for pid, node in nodes.items():
        node.create_time.return_value = details[pid].create_time
        node.parent.return_value = nodes.get(parents.get(pid))
    return nodes


class VllmEndpointTests(unittest.TestCase):
    def setUp(self):
        namespace = patch("gputaskman.linux.in_child_pid_namespace", return_value=False)
        self.namespace = namespace.start()
        self.addCleanup(namespace.stop)
        process = patch("gputaskman.vllm_endpoints.psutil.Process")
        self.process = process.start()
        self.addCleanup(process.stop)
        self.process.return_value = Mock(create_time=Mock(return_value=12.0),
                                         is_running=Mock(return_value=True), status=Mock(return_value="running"))

    def test_rejects_non_loopback_and_duplicate_mappings(self):
        self.assertEqual(endpoint_mappings(["1=http://127.0.0.1:8000", "2=http://127.0.0.1:8001/"]),
                         {1: 8000, 2: 8001})
        for values in (["0=http://127.0.0.1:8000"], ["1=http://localhost:8000"],
                       ["1=http://127.0.0.1:65536"], ["1=http://127.0.0.1:8000/metrics"],
                       ["1=http://127.0.0.1:8000@elsewhere"], ["1=https://127.0.0.1:8000"],
                       ["1=http://127.0.0.1:8000", "1=http://127.0.0.1:8001"],
                       ["1=http://127.0.0.1:8000", "2=http://127.0.0.1:08000"]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                endpoint_mappings(values)

    def test_multiple_endpoints_keep_telemetry_separate_from_gpu_bytes(self):
        with listener(metrics=METRICS) as (first, seen_first), listener(
                metrics=METRICS.replace("3.0", "5.0")) as (second, seen_second):
            sampler = EndpointSampler({10: first, 20: second})
            s = Snapshot(1, None, [], None, "", "", 1000, 321, None)
            baseline = to_dict(s)
            recorded = make_sample(lambda: s, vllm_endpoints=sampler)()
            readings = recorded.pop("vllm_endpoints")
            self.assertEqual(recorded, baseline)
            self.assertEqual([r["host_pid"] for r in readings], [10, 20])
            self.assertEqual([r["server"]["requests_running"] for r in readings], [3, 5])
            for r in readings:
                self.assertEqual(r["association"], "user-supplied")
                self.assertIsNone(r["unavailable_reason"])
                self.assertEqual(r["server"]["requests_waiting"], 0)
            self.assertEqual(to_dict(s)["vllm_endpoints"], readings)
            self.assertIn("user-supplied association", to_text(s))
            rendered = "\n".join(line.plain for line in GpuTaskManager().render_device(s).renderables)
            self.assertIn("user-supplied association", rendered)
            self.assertIn("runtime-reported", rendered)
            sampler.sample()  # cached success makes no additional GETs
        self.assertEqual(seen_first, [("/v1/models", None), ("/metrics", None)])
        self.assertEqual(seen_second, seen_first)

    def test_failed_models_prevents_metrics_and_failed_metrics_stays_unknown(self):
        models = {"data": [{"id": "org/model"}]}
        cases = [
            ([None], "unreachable"),
            ([UNAUTHORIZED], "/v1/models returned HTTP 401"),
            ([{"data": []}], "usable model IDs"),
            ([models, UNAUTHORIZED], "/metrics returned HTTP 401"),
            ([models, None], "/metrics is unreachable"),
            ([models, METRICS.replace("org/model", "other")], "single advertised model"),
        ]
        for responses, expected in cases:
            with self.subTest(expected=expected), patch("gputaskman.llm._get", side_effect=responses) as get:
                reading, = EndpointSampler({10: 8000}).sample()
                self.assertIn(expected, reading.unavailable_reason)
                if len(responses) == 1:
                    get.assert_called_once_with("http://127.0.0.1:8000/v1/models")
                    self.assertIsNone(reading.server)
                else:
                    self.assertEqual(get.call_count, 2)
                    self.assertIsNone(reading.server.requests_running)
                    self.assertIsNone(reading.server.kv_cache_usage)

    def test_refuses_gone_and_reused_pid_even_with_cached_result(self):
        sampler = EndpointSampler({10: 8000})
        with patch("gputaskman.llm._get", side_effect=[{"data": [{"id": "org/model"}]}, METRICS]) as get:
            self.assertIsNotNone(sampler.sample()[0].server)
            self.process.side_effect = psutil.NoSuchProcess(10)
            self.assertEqual(sampler.sample()[0].unavailable_reason, "process is gone")
            self.process.side_effect = None
            self.process.return_value.create_time.return_value = 13.0
            self.assertIn("PID was reused", sampler.sample()[0].unavailable_reason)
            self.assertEqual(get.call_count, 2)

    def test_refuses_to_resolve_host_pid_in_another_namespace(self):
        with patch("gputaskman.vllm_endpoints.sys.platform", "linux"), patch("gputaskman.llm._get") as get:
            self.namespace.return_value = True
            self.assertIn("host PID namespace unavailable", EndpointSampler({10: 8000}).sample()[0].text())
        self.process.assert_not_called()
        get.assert_not_called()


class VllmTests(unittest.TestCase):
    def test_vllm_topology_flags_are_value_aware(self):
        # vllm/engine/arg_utils.py aliases (-dp, -n, -r, -tp, -pp); vllm/utils/argparse_utils.py
        # FlexibleArgumentParser maps underscores to dashes and keeps argparse prefix matching.
        allowed = [
            [],
            ["--data-parallel-size", "1"], ["--data-parallel-size=1"], ["-dp", "1"], ["-dp=1"],
            ["--api-server-count", "1"], ["--api-server-count=1"],
            ["--distributed-executor-backend", "mp"], ["--distributed-executor-backend=mp"],
            ["--nnodes", "1"], ["--nnodes=1"], ["-n", "1"], ["-n=1"],
            ["--data_parallel_size", "1"], ["--api_server_count=1"], ["--distributed_executor_backend", "mp"],
            ["--tensor-parallel-size", "2"], ["-tp", "2"],
            ["--pipeline-parallel-size", "1"], ["--pipeline-parallel-size=1"], ["-pp", "1"], ["-pp=1"],
            ["--pipeline_parallel_size=1"],
            ["--data-parallel-size=1", "--api-server-count=1", "--distributed-executor-backend=mp"],
        ]
        rejected = [
            ["--data-parallel-size", "2"], ["--data-parallel-size=2"], ["-dp", "2"], ["-dp=2"],
            ["-dp2"], ["-dpn", "0"], ["-dpl", "2"],
            ["--data-parallel-rank", "0"], ["--data-parallel-size-local", "1"],
            ["--data-parallel-external-lb"],
            ["--api-server-count", "2"], ["--api-server-count=0"],
            ["--distributed-executor-backend", "ray"],
            ["--distributed-executor-backend=external_launcher"],
            ["--nnodes", "2"], ["--nnodes=2"], ["-n", "2"], ["-n2"],
            ["--node-rank", "0"], ["--node-rank=0"], ["-r", "0"], ["-r0"],
            ["--headless"], ["--config", "launch.yaml"], ["--config=launch.yaml"],
            ["--data_parallel_size", "2"], ["--api_server_count=2"], ["--distributed_executor_backend", "ray"],
            ["--node_rank", "0"], ["--data_parallel_rank=0"],
            ["--api-server", "2"], ["--nnode", "2"], ["--distributed-executor", "ray"], ["--head"],
            ["--conf", "launch.yaml"], ["--node-r", "0"],
            ["--pipeline-parallel-size", "2"], ["--pipeline-parallel-size=2"],
            ["-pp", "2"], ["-pp=2"], ["-pp2"],
            ["--pipeline-parallel", "1"], ["--pipeline-parallel=1"],
            ["--data-parallel-size"], ["-dp"], ["--api-server-count"],
            ["--distributed-executor-backend"], ["--nnodes"], ["--pipeline-parallel-size"],
            ["--data-parallel-size", "--api-server-count", "1"],
            ["--data-parallel-size=1", "--config", "launch.yaml"],
            ["-dp", "2", "--api-server-count", "1"],
        ]
        for args in allowed:
            with self.subTest(allowed=args):
                self.assertFalse(ProcDetail(10, "python", cmdline=LAUNCH + args).vllm_ambiguous)
        for args in rejected:
            with self.subTest(rejected=args):
                self.assertTrue(ProcDetail(10, "python", cmdline=LAUNCH + args).vllm_ambiguous)

    def test_signatures_are_hints_even_without_mapped_models_or_titles(self):
        cases = [
            ("vllm", LAUNCH, "server"),
            ("python3", ["/env/bin/python3", "/env/bin/vllm", "serve", "org/model"], "server"),
            ("python", ["python", "-u", "-m", "vllm.entrypoints.openai.api_server", "--model", "org/model"], "server"),
            ("VLLM::EngineCore", [], "worker"),
            ("VLLM::Worker", [], "worker"),
            ("VLLM::Worker_TP12", [], "worker"),
            ("python", ["VLLM::Worker_TP0"], "worker"),
            ("python", LAUNCH, "server"),  # inherited command line when setproctitle is absent
            ("vllm", ["vllm", "bench", "serve"], ""),
            ("python", ["python", "script.py", "-m", "vllm.entrypoints.openai.api_server"], ""),
            ("echo", ["echo", "-m", "vllm.entrypoints.openai.api_server"], ""),
            ("VLLM::Worker_TP0-extra", [], ""),
            ("VLLM::EngineCore_DP0", [], ""),
            ("VLLM::Worker_DP0_TP0", [], ""),
            ("VLLM::Worker_PP", [], ""),
            ("VLLM::Worker_PP-1", [], ""),
            ("VLLM::Worker_PP\uff10", [], ""),
            ("VLLM::Worker_PP0_TP", [], ""),
            ("VLLM::Worker_TP0_PP1", [], ""),
            ("VLLM::Worker_DP0_PP0_TP1", [], ""),
            ("python", ["VLLM::Worker_PP0_TP1-extra"], ""),
            ("python", ["python", "VLLM::Worker_PP0"], ""),
            ("VLLM::APIServer_0", [], ""),
            ("vllm-helper", [], ""),
        ]
        for name, cmd, role in cases:
            with self.subTest(name=name, cmd=cmd):
                d = ProcDetail(10, name, cmdline=cmd)
                self.assertEqual(d.vllm_role, role)
                self.assertEqual(classify(d, {}), "LLM" if role else "app")

    def test_pipeline_worker_titles_only_classify(self):
        for title in ("VLLM::Worker_PP0", "VLLM::Worker_PP12", "VLLM::Worker_PP0_TP0", "VLLM::Worker_PP1_TP12"):
            for name, cmd in ((title, []), ("python", [title]), (title, LAUNCH)):
                with self.subTest(name=name, cmd=cmd):
                    d = ProcDetail(10, name, cmdline=cmd, runtimes=["PyTorch", "CUDA"])
                    self.assertEqual(classify(d, {}), "LLM")
                    self.assertEqual(d.vllm_role, "pipeline-worker")
                    self.assertFalse(d.has_model_evidence)

    def test_models_are_full_identifiers_only(self):
        for bad in (None, [], {}, {"data": None}, {"data": {}}, {"data": [None]},
                    {"data": [{"id": 5}]}, {"data": [{"id": ""}]}, {"data": [{"id": "  "}]}):
            with self.subTest(response=bad):
                self.assertIsNone(vllm_models(bad))
        self.assertEqual(vllm_models({"data": []}), [])
        model = vllm_models({"data": [{"id": "org/model", "size": 100, "max_model_len": 200}]})[0]
        self.assertEqual(model["name"], "org/model")
        self.assertTrue(all(value is None for key, value in model.items() if key != "name"))

    def test_one_endpoint_cache_origin_and_credential_isolation(self):
        with listener(locked=True) as (port, seen):
            p = ServerProber()
            own = ("process", 1, 100)
            parent = ("parent", ((1, 100),))
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=own))
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 2)  # /v1/models, then a keyless /metrics
            self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertEqual(p.locked_port([port], kind="vllm", origin=parent), port)
            self.assertIsNone(p.locked_port([port], "private-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 3)  # a 401 on /v1/models stops before /metrics
            self.assertIsNone(seen[-1][1])
            self.assertIsNotNone(p.get([port], "different-key", kind="vllm", origin=own))
            self.assertEqual(len(seen), 5)  # changed keys do not use the previous cache
            self.assertIsNotNone(p.get([port], "private-key", kind="vllm", origin=("process", 1, 101)))
            self.assertEqual(len(seen), 7)  # reused PID/port does not use old identity
            self.assertEqual({path for path, _ in seen}, {"/v1/models", "/metrics"})
            self.assertTrue(all(auth is None for path, auth in seen if path == "/metrics"))
            self.assertNotIn("private-key", repr(vars(p)))
            with patch("gputaskman.llm.time.time", return_value=time.time() + 31):
                self.assertIsNone(p.get([port], kind="vllm", origin=parent))
            self.assertEqual(len(seen), 8)
            self.assertEqual(p.locked_port([port], kind="vllm", origin=parent), port)

    def test_metrics_gauges_zero_stays_zero(self):
        self.assertEqual(vllm_metrics(METRICS, ["org/model"]),
                         {"requests_running": 3, "requests_waiting": 0, "kv_cache_usage": 0.42})

    def test_metrics_served_model_aliases(self):
        # vLLM labels metrics with the first --served-model-name; /v1/models lists every alias.
        text = METRICS.replace('model_name="org/model"', 'model_name="production-llm"')
        self.assertEqual(vllm_metrics(text, ["production-llm", "my-model"])["requests_running"], 3)
        self.assertEqual(vllm_metrics(text, ["my-model", "production-llm"])["requests_running"], 3)
        self.assertEqual(vllm_metrics(text, ["org/model"]), NO_GAUGES)

    def test_metrics_identity_must_be_one_engine_and_one_model(self):
        cases = {
            "second engine": METRICS + 'vllm:num_requests_running{engine="1",model_name="org/model"} 1\n',
            "second model": METRICS + 'vllm:num_requests_running{engine="0",model_name="other"} 1\n',
            "no model label": METRICS.replace(',model_name="org/model"} 3.0', "} 3.0"),
            "no engine label anywhere": METRICS.replace('engine="0",', ""),
            "one sample without engine": METRICS.replace('engine="0",model_name="org/model"} 3.0',
                                                         'model_name="org/model"} 3.0'),
            "empty engine label": METRICS.replace('engine="0"', 'engine=""'),
            "empty model label": METRICS.replace('model_name="org/model"', 'model_name=""'),
            "malformed labels": METRICS.replace('engine="0",model_name="org/model"} 3.0', 'engine=0} 3.0'),
            "no gauges": "# nothing here\nvllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model\"} 1\n",
            "empty": "",
        }
        for reason, text in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(vllm_metrics(text, ["org/model", "other"]), NO_GAUGES)

    def test_metrics_invalid_samples_stay_unknown_individually(self):
        run = 'vllm:num_requests_running{engine="0",model_name="org/model"} 3.0'
        kv = 'vllm:kv_cache_usage_perc{engine="0",model_name="org/model"} 0.42'
        cases = [
            (METRICS.replace(run, run + "\n" + run), "requests_running"),  # duplicate sample
            (METRICS.replace(run, run.replace("3.0", "-1")), "requests_running"),
            (METRICS.replace(run, run.replace("3.0", "2.5")), "requests_running"),
            (METRICS.replace(run, run.replace("3.0", "abc")), "requests_running"),
            (METRICS.replace(run + "\n", ""), "requests_running"),  # missing
            (METRICS.replace(kv, kv.replace("0.42", "NaN")), "kv_cache_usage"),
            (METRICS.replace(kv, kv.replace("0.42", "+Inf")), "kv_cache_usage"),
            (METRICS.replace(kv, kv.replace("0.42", "42")), "kv_cache_usage"),  # a percent, not a fraction
            (METRICS.replace(kv, kv.replace("0.42", "-0.1")), "kv_cache_usage"),
        ]
        for text, key in cases:
            with self.subTest(text=text.splitlines()[2:3], key=key):
                gauges = vllm_metrics(text, ["org/model"])
                self.assertIsNone(gauges[key])
                self.assertEqual(gauges["requests_waiting"], 0)  # other gauges are unaffected

    def test_metrics_exposition_details(self):
        cases = [
            METRICS.replace('engine="0",model_name="org/model"}', 'engine="0",model_name="org/model",}'),
            METRICS.replace('"org/model"} 3.0', '"org/model"} 3.0 1700000000000'),  # timestamp
            METRICS.replace('engine="0",model_name="org/model"', 'model_name="org/model",engine="0"'),
        ]
        for text in cases:
            with self.subTest(text=text.splitlines()[2]):
                self.assertEqual(vllm_metrics(text, ["org/model"])["requests_running"], 3)
        quoted = METRICS.replace('model_name="org/model"', r'model_name="org/\"q\"\\x"')
        self.assertEqual(vllm_metrics(quoted, ['org/"q"\\x'])["kv_cache_usage"], 0.42)

    def test_metrics_probe_is_keyless_and_only_after_models(self):
        with listener(metrics=METRICS) as (port, seen):
            server = probe_server(port, key="own-key", kind="vllm")
        self.assertEqual(seen, [("/v1/models", "Bearer own-key"), ("/metrics", None)])
        self.assertEqual((server.requests_running, server.requests_waiting, server.kv_cache_usage), (3, 0, 0.42))
        with listener(locked=True, metrics=METRICS) as (port, seen):
            server = probe_server(port, key="own-key", kind="vllm")
        self.assertEqual(server.models[0]["name"], "org/model")  # a locked /metrics keeps the model IDs
        self.assertEqual((server.requests_running, server.requests_waiting, server.kv_cache_usage), (None,) * 3)
        with listener(metrics=METRICS) as (port, seen), patch("gputaskman.llm.vllm_models", return_value=None):
            self.assertIsNone(probe_server(port, kind="vllm"))
        self.assertEqual([path for path, _ in seen], ["/v1/models"])

    def test_metrics_reported_with_provenance_and_no_memory_change(self):
        with listener(metrics=METRICS) as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {20: [port]}, {10: 20})
        row = snap.procs[0]
        self.assertEqual(snap.attributed, 512 * MiB)
        self.assertEqual([(s.kind, s.bytes) for s in row.llm.segments], [("unknown", 512 * MiB)])
        server = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertEqual((server["requests_running"], server["requests_waiting"], server["kv_cache_usage"]),
                         (3, 0, 0.42))
        text = to_text(snap)
        self.assertIn("vLLM /metrics (runtime-reported): requests running 3, waiting 0, KV-cache pool 42.0%", text)
        self.assertIn("not of GPU memory", text)
        self.assertIn("server source: parent process", text)

    def test_unknown_gauges_are_null_and_not_displayed(self):
        with listener() as (port, _):  # /metrics answers JSON, not Prometheus text
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {20: [port]}, {10: 20})
        server = to_dict(snap)["processes"][0]["llm"]["server"]
        self.assertEqual({k: server[k] for k in NO_GAUGES}, NO_GAUGES)
        text = to_text(snap)
        self.assertNotIn("vLLM /metrics", text)
        self.assertNotIn("KV-cache pool", text)
        self.assertNotIn("token rates", text)
        self.assertNotIn("token_sample", json.dumps(to_dict(snap)))

    def test_token_counters_need_one_verified_identity(self):
        gen = 'vllm:generation_tokens_total{engine="0",model_name="org/model"} 4000.0\n'
        text = METRICS + gen
        self.assertEqual(vllm_token_counters(text, ["org/model"], 5.0),
                         TokenSample(5.0, ("0", "org/model"), 1234.0, 4000.0))
        rejected = {
            "second engine": text + gen.replace('engine="0"', 'engine="1"'),
            "no engine": text.replace('vllm:generation_tokens_total{engine="0",', "vllm:generation_tokens_total{"),
            "unadvertised model": text.replace('model_name="org/model"', 'model_name="other"'),
            "no counters": METRICS.replace("vllm:prompt_tokens_total", "vllm:prompt_tokens_other"),
        }
        for reason, bad in rejected.items():
            with self.subTest(reason=reason):
                self.assertIsNone(vllm_token_counters(bad, ["org/model"], 5.0))
        for bad_value in ("-1", "NaN", "abc"):
            with self.subTest(value=bad_value):
                sample = vllm_token_counters(text.replace("4000.0", bad_value), ["org/model"], 5.0)
                self.assertEqual((sample.prompt, sample.generation), (1234.0, None))
        sample = vllm_token_counters(text + gen, ["org/model"], 5.0)  # duplicated series
        self.assertEqual((sample.prompt, sample.generation), (1234.0, None))

    def test_token_rates_between_two_readings(self):
        identity = ("0", "org/model")
        before = TokenSample(100.0, identity, 10000.0, 4000.0)
        self.assertEqual(vllm_token_rates(before, TokenSample(103.0, identity, 10600.0, 4300.0)), (200.0, 100.0))
        self.assertEqual(vllm_token_rates(before, TokenSample(103.0, identity, 10000.0, 4000.0)), (0.0, 0.0))
        cases = {
            "first reading": (None, TokenSample(103.0, identity, 10600.0, 4300.0), (None, None)),
            "other engine": (before, TokenSample(103.0, ("1", "org/model"), 10600.0, 4300.0), (None, None)),
            "other model": (before, TokenSample(103.0, ("0", "other"), 10600.0, 4300.0), (None, None)),
            "no time passed": (before, TokenSample(100.0, identity, 10600.0, 4300.0), (None, None)),
            "clock backwards": (before, TokenSample(99.0, identity, 10600.0, 4300.0), (None, None)),
            "stale baseline": (before, TokenSample(160.5, identity, 10600.0, 4300.0), (None, None)),
            "prompt reset": (before, TokenSample(103.0, identity, 50.0, 4300.0), (None, 100.0)),
            "missing generation": (before, TokenSample(103.0, identity, 10600.0, None), (200.0, None)),
            "missing baseline": (TokenSample(100.0, identity, None, 4000.0),
                                 TokenSample(103.0, identity, 10600.0, 4300.0), (None, 100.0)),
        }
        for reason, (a, b, expected) in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(vllm_token_rates(a, b), expected)

    def test_token_rates_across_cached_probes(self):
        counts = {"prompt": 10000, "generation": 4000}
        clock = [100.0]

        def metrics():
            return (METRICS.replace("vllm:prompt_tokens_total{engine=\"0\",model_name=\"org/model\"} 1234.0",
                                    f'vllm:prompt_tokens_total{{engine="0",model_name="org/model"}} {counts["prompt"]}')
                    + f'vllm:generation_tokens_total{{engine="0",model_name="org/model"}} {counts["generation"]}\n')

        def probe(origin=("process", 1, 100), step=3.0, **new_counts):
            clock[0] += step
            counts.update(new_counts)
            return p.get([port], kind="vllm", origin=origin)

        with listener(metrics=metrics) as (port, seen), \
                patch("gputaskman.llm.time.monotonic", side_effect=lambda: clock[0]), \
                patch("gputaskman.llm.time.time", side_effect=lambda: clock[0]):
            p = ServerProber()
            first = probe(step=0.0)
            self.assertEqual((first.prompt_tok_s, first.gen_tok_s), (None, None))  # one reading: --once stays null
            self.assertIsNone(vllm_rate_text(first))
            self.assertIs(probe(step=1.0), first)  # cached: no new reading, no rate from refreshes
            busy = probe(step=2.0, prompt=10600, generation=4300)
            self.assertEqual((busy.prompt_tok_s, busy.gen_tok_s), (200.0, 100.0))
            idle = probe()
            self.assertEqual((idle.prompt_tok_s, idle.gen_tok_s), (0.0, 0.0))
            self.assertEqual(vllm_rate_text(idle), "vLLM token rates (derived from /metrics counters): "
                                                   "prompt 0.0 tok/s, generation 0.0 tok/s")
            reset = probe(prompt=50, generation=20)
            self.assertEqual((reset.prompt_tok_s, reset.gen_tok_s), (None, None))
            after = probe(prompt=350, generation=170)
            self.assertEqual((after.prompt_tok_s, after.gen_tok_s), (100.0, 50.0))
            restarted = probe(origin=("process", 1, 101), prompt=650, generation=320)
            self.assertEqual((restarted.prompt_tok_s, restarted.gen_tok_s), (None, None))
            stale = probe(step=61.0, prompt=950, generation=470)
            self.assertEqual((stale.prompt_tok_s, stale.gen_tok_s), (None, None))
        self.assertEqual(sum(path == "/metrics" for path, _ in seen), 7)

    def test_token_rates_keep_provenance_and_stay_out_of_json(self):
        server = ServerInfo("vllm", "http://127.0.0.1:8000", models=[{"name": "org/model"}],
                            prompt_tok_s=200.0, gen_tok_s=None,
                            token_sample=TokenSample(1.0, ("0", "org/model"), 10.0, None))
        self.assertEqual(vllm_rate_text(server), "vLLM token rates (derived from /metrics counters): "
                                                 "prompt 200.0 tok/s, generation n/a tok/s")
        view = build_view(ProcDetail(10, "VLLM::EngineCore"), 512 * MiB, 0, server)
        notes = " ".join(view.notes)
        self.assertIn("derived from two /metrics counter readings", notes)
        self.assertIn("neither submitted nor computed prefill tokens", notes)
        self.assertEqual([(s.kind, s.bytes) for s in view.segments], [("unknown", 512 * MiB)])
        from gputaskman.report import _server_dict
        data = _server_dict(server)
        self.assertNotIn("token_sample", data)
        self.assertEqual((data["prompt_tok_s"], data["gen_tok_s"]), (200.0, None))
        json.dumps(data)
        self.assertIsNone(vllm_rate_text(ServerInfo("llama-server", "u", gen_tok_s=5.0)))

    def test_unauthenticated_parent_redirect_is_not_followed(self):
        with listener(redirect=True) as (port, seen):
            self.assertIsNone(probe_server(port, kind="vllm"))
            self.assertEqual(seen, [("/v1/models", None)])

    def sample(self, details, ports, parents, *, nodes=None, prober=None):
        c = collector(details, ports)
        if prober is not None:
            c.prober = prober
        nodes = nodes or chain(details, parents)
        with patch("gputaskman.collector.BACKEND", "nvml"), \
                patch("gputaskman.collector.psutil.Process", side_effect=lambda pid: nodes[pid]), \
                patch("gputaskman.procinfo._create_time", side_effect=lambda pid: details[pid].create_time):
            return c, c.sample()

    def test_collector_two_hops_no_files_no_invented_memory(self):
        with listener() as (port, seen):
            details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                       20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                       30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {30: [port]}, {10: 20, 20: 30})
        row = snap.procs[0]
        self.assertEqual(row.kind, "LLM")
        self.assertEqual(row.llm.server_source, "parent")
        self.assertEqual(row.llm.server.models[0]["name"], "org/model")
        self.assertIn("reported (parent API): org/model", row.inside)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])
        self.assertEqual(row.gpu.dedicated, 512 * MiB)
        self.assertEqual(snap.attributed, 512 * MiB)
        self.assertEqual([(s.kind, s.bytes) for s in row.llm.segments], [("unknown", 512 * MiB)])
        self.assertEqual(row.llm.models, [])
        self.assertEqual(row.llm.files, [])
        self.assertIsNone(row.llm.kv_per_token)
        self.assertIsNone(row.llm.n_ctx)
        data = to_dict(snap)["processes"][0]["llm"]
        self.assertEqual(data["server_source"], "parent")
        self.assertEqual(data["server"]["models"][0]["name"], "org/model")
        text = to_text(snap)
        self.assertIn("parent process", text)
        self.assertIn("API-reported model ID: org/model", text)
        self.assertIn("do not prove this process's model residency", text)

    def test_upstream_default_single_gpu_and_tp_layouts(self):
        # Default CLI calls run_server in the launcher process (no set_process_title there).
        # APIServer_<index> titles belong to APIServerProcessManager's multi-API worker path.
        with listener() as (port, seen):
            for name in ("VLLM::EngineCore", "VLLM::Worker", "VLLM::Worker_TP0", "VLLM::Worker_TP1"):
                with self.subTest(name=name):
                    details = {10: ProcDetail(10, name, create_time=3),
                               20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                               30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
                    parents = {10: 30} if name == "VLLM::EngineCore" else {10: 20, 20: 30}
                    _, snap = self.sample(details, {30: [port]}, parents)
                    self.assertEqual(snap.procs[0].llm.server_source, "parent")
                    self.assertEqual(snap.procs[0].llm.server.models[0]["name"], "org/model")
            self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)] * 4)

    def test_pipeline_workers_never_probe_own_or_parent_listeners(self):
        # The server command may omit the pipeline size. Even a single exclusive port is insufficient.
        mapped = MappedModel("weights.safetensors", 1024, None, False)
        for name, cmd, models in (("VLLM::Worker_PP0", LAUNCH + ["--log-file", "server.log"], []),
                                  ("VLLM::Worker_PP0", LAUNCH + ["--log-file", "/server.log", "-c", "512",
                                                                 "--no-kv-offload"], [mapped]),
                                  ("python", ["VLLM::Worker_PP1_TP0"], [mapped])):
            for listener_pid in (10, 30):
                with self.subTest(name=name, cmd=cmd, listener_pid=listener_pid):
                    details = {10: ProcDetail(10, name, cmdline=cmd, models=models, create_time=3),
                               20: ProcDetail(20, "VLLM::EngineCore", create_time=2),
                               30: ProcDetail(30, "python", cmdline=LAUNCH, create_time=1)}
                    with patch("gputaskman.llm.probe_server") as probe, patch("gputaskman.llm.parse_load_log") as log:
                        _, snap = self.sample(details, {listener_pid: [8000]}, {10: 20, 20: 30})
                    probe.assert_not_called()
                    log.assert_not_called()
                    row = snap.procs[0]
                    self.assertEqual(row.kind, "LLM")
                    self.assertEqual(snap.attributed, 512 * MiB)
                    self.assertIn("vLLM pipeline worker", to_text(snap))
                    item = to_dict(snap)["processes"][0]
                    if models:
                        self.assertIn("API discovery skipped", " ".join(item["llm"]["notes"]))
                        self.assertIn("API discovery skipped", " ".join(row.llm.notes))
                        self.assertIsNone(row.llm.server)
                        self.assertIsNone(row.llm.server_source)
                        self.assertEqual(row.llm.other_files, [mapped])
                        self.assertEqual(row.llm.flags, {})
                        self.assertIsNone(item["llm"]["offload"])
                    else:
                        self.assertIsNone(row.llm)
                        self.assertNotIn("llm", item)
                        self.assertIn("API discovery skipped", item["vllm_note"])

    def test_worker_launch_arguments_are_not_llama_settings(self):
        inherited = LAUNCH + ["--log-file", os.path.abspath("launcher.log"), "-c", "512", "--no-kv-offload",
                              "--cpu-offload-gb", "4"]
        for name in ("VLLM::EngineCore", "VLLM::Worker", "VLLM::Worker_TP0"):
            with self.subTest(name=name), patch("gputaskman.llm.parse_load_log") as log:
                d = ProcDetail(10, name, cmdline=inherited)
                view = build_view(d, 512 * MiB, 0, None)
                log.assert_not_called()
                self.assertEqual(view.flags, {})
                self.assertIsNone(view.n_ctx)
                self.assertIsNone(view.offload)

    def test_inherited_model_argument_is_not_worker_model_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.safetensors")
            with open(path, "wb") as f:
                f.truncate(4 * MiB)
            for name in ("VLLM::Worker_TP0", "VLLM::Worker_PP0"):
                with self.subTest(name=name):
                    d = ProcDetail(10, name, cmdline=LAUNCH + ["--model", path, "--diffusion-model", path])
                    inspector = ProcInspector()
                    with patch("gputaskman.procinfo._memory_maps", return_value=[]):
                        inspector.scan(d)
                    self.assertFalse(d.has_model_evidence)
                    self.assertEqual(classify(d, {}), "LLM")
                    maps = [SimpleNamespace(path=path, rss=1), SimpleNamespace(path="libtorch_cpu.so", rss=0)]
                    with patch("gputaskman.procinfo._memory_maps", return_value=maps):
                        inspector.scan(d)
                    self.assertEqual([(m.path, m.sources) for m in d.models], [(path, ["mapped"])])

    def test_pipeline_parent_cannot_link_a_worker_to_a_server(self):
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                   20: ProcDetail(20, "VLLM::Worker_PP0", cmdline=LAUNCH, create_time=2),
                   30: ProcDetail(30, "python", cmdline=LAUNCH + ["--cpu-offload-gb", "8"], create_time=1)}
        with patch("gputaskman.llm.probe_server") as probe:
            _, snap = self.sample(details, {30: [8000]}, {10: 20, 20: 30})
        probe.assert_not_called()
        self.assertIsNone(snap.procs[0].llm.offload)

    def test_ambiguous_listeners_do_not_hide_verified_parent_settings(self):
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2),
                   20: ProcDetail(20, "python", cmdline=LAUNCH + ["--cpu-offload-gb", "8"], create_time=1)}
        nodes = chain(details, {10: 20})
        with patch("gputaskman.llm.probe_server") as probe:
            _, snap = self.sample(details, {20: [8000, 8001]}, {}, nodes=nodes)
        probe.assert_not_called()
        nodes[10].parent.assert_called_once_with()
        self.assertEqual(snap.procs[0].llm.offload.source, "parent")
        self.assertEqual(snap.procs[0].llm.offload.cpu_offload_gb, 8)

    def test_unclear_ancestry_or_listeners_never_probe(self):
        for reason in ("two servers", "shared port", "two ports", "unrelated parent",
                       "newer parent", "reused parent", "reused worker", "unknown start", "cycle",
                       "distributed parent", "distributed worker", "protected parent", "no parent",
                       "own and parent", "worker listener"):
            with self.subTest(reason=reason):
                details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=3),
                           20: ProcDetail(20, "python", cmdline=list(LAUNCH), create_time=2),
                           30: ProcDetail(30, "python", cmdline=list(LAUNCH), create_time=1)}
                ports, parents = {20: [8000]}, {10: 20}
                if reason == "two servers":
                    ports[30], parents[20] = [8001], 30
                elif reason == "shared port":
                    ports[30] = [8000]
                elif reason == "two ports":
                    ports[20] = [8000, 8001]
                elif reason == "unrelated parent":
                    details[20].cmdline = ["python", "unrelated.py"]
                elif reason == "newer parent":
                    details[20].create_time = 4
                elif reason == "unknown start":
                    details[20].create_time = 0
                elif reason == "cycle":
                    parents[20] = 10
                elif reason.startswith("distributed"):
                    details[20 if reason.endswith("parent") else 10].cmdline += ["--data-parallel-size", "2"]
                elif reason == "no parent":
                    parents = {}
                elif reason == "own and parent":
                    ports[10] = [8001]
                elif reason == "worker listener":
                    details[20].name, details[20].cmdline = "VLLM::EngineCore", []
                nodes = chain(details, parents)
                if reason in ("reused parent", "reused worker"):
                    nodes[20 if reason.endswith("parent") else 10].create_time.return_value = 99
                if reason == "protected parent":
                    nodes[10].parent.side_effect = psutil.AccessDenied(10)
                with patch("gputaskman.llm.probe_server") as probe:
                    _, snap = self.sample(details, ports, parents, nodes=nodes)
                probe.assert_not_called()
                self.assertIsNone(snap.procs[0].llm.server)

    def test_parent_401_does_not_receive_worker_key_or_use_authenticated_cache(self):
        with listener(locked=True) as (port, seen):
            details = {10: ProcDetail(10, "VLLM::EngineCore",
                                      cmdline=LAUNCH + ["--api-key", "private-worker-key"], create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH + ["--api-key", "private-worker-key"],
                                      create_time=1)}
            prober = ServerProber()
            self.assertIsNotNone(prober.get([port], "private-worker-key", kind="vllm", origin=("process", 20, 1)))
            c, snap = self.sample(details, {20: [port]}, {10: 20}, prober=prober)
        self.assertIsNone(snap.procs[0].llm.server)
        self.assertIn("Parent-process API locked (401)", " ".join(snap.procs[0].llm.notes))
        self.assertEqual([path for path, _ in seen], ["/v1/models", "/metrics", "/v1/models"])
        self.assertIsNotNone(seen[0][1])
        self.assertIsNone(seen[1][1])  # /metrics never receives a key, even on the own port
        self.assertIsNone(seen[2][1])
        self.assertNotIn("private-worker-key", json.dumps(to_dict(snap)))
        self.assertNotIn("private-worker-key", to_text(snap))
        self.assertNotIn("private-worker-key", repr(vars(c.prober)))

    def test_own_listener_keeps_own_provenance(self):
        with listener() as (port, seen):
            details = {10: ProcDetail(10, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = self.sample(details, {10: [port]}, {})
        self.assertEqual(snap.procs[0].llm.server_source, "process")
        self.assertIn("reported (API): org/model", snap.procs[0].inside)
        self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])

    def test_api_unavailable_does_not_change_measured_memory(self):
        for response in (None, {"error": "disabled"}, {"data": [None]}):
            with self.subTest(response=response):
                details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                           20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
                with patch("gputaskman.llm._get", return_value=response):
                    _, snap = self.sample(details, {20: [8000]}, {10: 20})
                self.assertIsNone(snap.procs[0].llm.server)
                self.assertEqual(snap.attributed, 512 * MiB)

    def test_real_child_ancestry_and_http_through_collector(self):
        """Real cheap processes/listener, not a vLLM runtime or a synthetic ancestry lookup."""
        with listener() as (port, seen):
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                c = collector({}, {})
                c.inspector = ProcInspector()
                original_new = c.inspector._new

                def details(pid):
                    d = original_new(pid)
                    if pid == os.getpid():
                        d.cmdline = LAUNCH
                    elif pid == child.pid:
                        d.cmdline = LAUNCH  # no setproctitle; inherited launch signature
                    return d

                c.inspector._new = details
                c.inspector.needs_scan = Mock(return_value=False)
                c.counters.sample.return_value = (
                    {0: {child.pid: ProcGpu(dedicated=512 * MiB, shared=0)}},
                    {0: AdapterGpu(dedicated=512 * MiB, shared=0)})
                connections = [SimpleNamespace(status=psutil.CONN_LISTEN, pid=os.getpid(),
                                               laddr=SimpleNamespace(port=port))]
                with patch("gputaskman.collector.BACKEND", "nvml"), \
                        patch("gputaskman.procinfo.psutil.net_connections", return_value=connections):
                    snap = c.sample()
                    again = c.sample()
                self.assertEqual(snap.procs[0].llm.server_source, "parent")
                self.assertEqual(again.procs[0].llm.server.models[0]["name"], "org/model")
                self.assertEqual(seen, [("/v1/models", None), ("/metrics", None)])
            finally:
                child.terminate()
                child.wait(timeout=5)


class VllmUiTests(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_title_explains_why_discovery_was_skipped(self):
        details = {10: ProcDetail(10, "VLLM::Worker_PP0", create_time=2)}
        _, snap = VllmTests().sample(details, {}, {})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("vLLM pipeline worker", text)
                self.assertIn("API discovery skipped", text)

    async def test_parent_report_in_table_inspector_and_json(self):
        with listener() as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = VllmTests().sample(details, {20: [port]}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("parent process; API report, not worker residency", text)
                self.assertIn("API-reported model ID: org/model", text)
                self.assertNotIn("vLLM /metrics", text)

    async def test_metrics_gauges_in_inspector(self):
        with listener(metrics=METRICS) as (port, _):
            details = {10: ProcDetail(10, "VLLM::EngineCore", create_time=2),
                       20: ProcDetail(20, "python", cmdline=LAUNCH, create_time=1)}
            _, snap = VllmTests().sample(details, {20: [port]}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("vLLM /metrics (runtime-reported): requests running 3, waiting 0, "
                              "KV-cache pool 42.0%", text)

    async def test_offload_settings_in_inspector_for_verified_parent_worker(self):
        parent_cmd = LAUNCH + ["--tensor-parallel-size", "2", "--cpu-offload-gb", "64",
                               "--cpu-offload-params", "experts", "--kv-offloading-size", "128",
                               "--kv-offloading-backend", "native"]
        details = {10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2),
                   20: ProcDetail(20, "python", cmdline=parent_cmd, create_time=1)}
        _, snap = VllmTests().sample(details, {}, {10: 20})
        with patch.object(GpuTaskManager, "poll"), patch("gputaskman.app.BACKEND", "nvml"):
            app = GpuTaskManager()
            app.selected_key = "10"
            async with app.run_test(size=(180, 50)) as pilot:
                app.apply(snap)
                await pilot.pause()
                text = "\n".join(getattr(line, "plain", "") for line in
                                 app.query_one("#inspector", Static).content.renderables)
                self.assertIn("Offload settings (runtime-configured, parent process launch flags; "
                              "not measured residency):", text)
                self.assertIn("CPU weight offload 64 GiB/GPU (params: experts)", text)
                self.assertIn("KV offload 128 GiB total (native)", text)


class VllmOffloadTests(unittest.TestCase):
    def test_no_offload_flags_returns_none_even_with_config(self):
        self.assertIsNone(parse_vllm_offload(LAUNCH))
        self.assertIsNone(parse_vllm_offload(LAUNCH + ["--config", "launch.yaml"]))

    def test_parses_uva_prefetch_kv_and_swap_with_underscores_and_equals(self):
        cmd = LAUNCH + [
            "--offload_backend=uva",
            "--cpu_offload_gb", "32.5",
            "--cpu-offload-params", "experts", "w2_weight",
            "--offload-group-size=8",
            "--offload_num_in_group", "2",
            "--offload-prefetch-step", "1",
            "--offload_params", "mlp.experts",
            "--kv_offloading_size=64",
            "--kv-offloading-backend", "lmcache",
            "--swap_space", "8",
            "--config", "serve.yaml",
        ]
        parsed = parse_vllm_offload(cmd, source="process")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.runtime, "vllm")
        self.assertEqual(parsed.offload_backend, "uva")
        self.assertEqual(parsed.cpu_offload_gb, 32.5)
        self.assertEqual(parsed.cpu_offload_params, ["experts", "w2_weight"])
        self.assertEqual(parsed.offload_group_size, 8)
        self.assertEqual(parsed.offload_num_in_group, 2)
        self.assertEqual(parsed.offload_prefetch_step, 1)
        self.assertEqual(parsed.offload_params, ["mlp.experts"])
        self.assertEqual(parsed.kv_offloading_size_gib, 64.0)
        self.assertEqual(parsed.kv_offloading_backend, "lmcache")
        self.assertEqual(parsed.swap_space_gib, 8.0)
        self.assertTrue(parsed.config_file_present)

        data = offload_dict(parsed)
        self.assertEqual(data["provenance"], "runtime-configured")
        self.assertEqual(data["runtime"], "vllm")
        self.assertNotIn("n_cpu_moe", data)
        text = offload_text(parsed)
        self.assertIn("CPU weight offload 32.5 GiB/GPU (params: experts, w2_weight)", text)
        self.assertIn("prefetch group 8 layers (2/group, prefetch 1, params: mlp.experts)", text)
        self.assertIn("KV offload 64 GiB total (lmcache)", text)
        self.assertIn("KV swap space 8 GiB/GPU", text)
        self.assertIn("--config file not read", text)

    def test_rejects_invalid_values_and_preserves_explicit_zero(self):
        bad = parse_vllm_offload(LAUNCH + [
            "--cpu-offload-gb", "NaN",
            "--kv-offloading-size", "inf",
            "--swap-space", "-4",
            "--offload-num-in-group", "0",
            "--offload-group-size", "-2",
            "--api-key", "--cpu-offload-gb",
        ])
        self.assertIsNone(bad)
        explicit_zero = parse_vllm_offload(LAUNCH + ["--cpu-offload-gb", "0"])
        self.assertIsNotNone(explicit_zero)
        self.assertEqual(explicit_zero.cpu_offload_gb, 0.0)
        missing_val = parse_vllm_offload(LAUNCH + ["--cpu-offload-gb", "--kv-offloading-size", "16"])
        self.assertIsNone(missing_val.cpu_offload_gb)
        self.assertEqual(missing_val.kv_offloading_size_gib, 16.0)
        many = parse_vllm_offload(LAUNCH + ["--cpu-offload-params"] + [f"p{i}" for i in range(MAX_OFFLOAD_PARAMS + 5)])
        self.assertEqual(len(many.cpu_offload_params), MAX_OFFLOAD_PARAMS)

    def test_worker_inherits_offload_only_from_verified_unambiguous_parent(self):
        parent_cmd = LAUNCH + ["--tensor-parallel-size", "2", "--cpu-offload-gb", "64", "--kv-offloading-size", "128"]
        details = {
            10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2.0),
            20: ProcDetail(20, "python", cmdline=parent_cmd, create_time=1.0),
        }
        _, snap = VllmTests().sample(details, {}, {10: 20})
        self.assertEqual(snap.attributed, 512 * MiB)
        data = to_dict(snap)["processes"][0]["llm"]["offload"]
        self.assertEqual(data["source"], "parent")
        self.assertEqual(data["provenance"], "runtime-configured")
        self.assertEqual(data["cpu_offload_gb"], 64.0)
        self.assertEqual(data["kv_offloading_size_gib"], 128.0)
        text = to_text(snap)
        self.assertIn("parent process launch flags; not measured residency", text)
        self.assertIn("CPU weight offload 64 GiB/GPU", text)
        self.assertIn("KV offload 128 GiB total", text)

        ambig_details = {
            10: ProcDetail(10, "VLLM::Worker_TP0", create_time=2.0),
            20: ProcDetail(20, "python", cmdline=parent_cmd + ["--data-parallel-size", "2"], create_time=1.0),
        }
        _, snap_ambig = VllmTests().sample(ambig_details, {}, {10: 20})
        self.assertIsNone(to_dict(snap_ambig)["processes"][0]["llm"]["offload"])

        nodes = chain(details, {10: 20})
        nodes[20].create_time.return_value = 99.0
        _, snap_recycled = VllmTests().sample(details, {}, {10: 20}, nodes=nodes)
        self.assertIsNone(to_dict(snap_recycled)["processes"][0]["llm"]["offload"])

