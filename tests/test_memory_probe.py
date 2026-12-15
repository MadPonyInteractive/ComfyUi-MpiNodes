"""CPU checks for memory_probe (Cubric Studio MPI-1448): one `mpi.memory_peak` per prompt, sent to the
client that queued it, carrying the highest reading of each kind and the prompt's outcome.

No engine needed (any python with psutil):

    python tests/test_memory_probe.py
"""
import importlib
import os
import sys
import threading
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pkg = types.ModuleType("mpinodes")
pkg.__path__ = [ROOT]
sys.modules["mpinodes"] = pkg
mp = importlib.import_module("mpinodes.memory_probe")


class _Stop(Exception):
    pass


class FakeQueue:
    def __init__(self, timeline, history):
        self.mutex = threading.RLock()
        self.timeline = timeline   # one entry per loop pass: None or (prompt_id, client_id)
        self.history = history
        self.tick = 0

    @property
    def currently_running(self):
        now = self.timeline[min(self.tick, len(self.timeline) - 1)]
        prompt = {"3": {"class_type": "UNETLoader"}, "5": {"class_type": "SamplerCustom"}, "9": {"class_type": "VAEDecode"}}
        return {} if now is None else {0: (1, now[0], prompt, {"client_id": now[1]}, [])}

    def get_history(self, prompt_id=None):
        return {prompt_id: self.history[prompt_id]} if prompt_id in self.history else {}


class FakeServer:
    def __init__(self, queue, nodes=None):
        self.prompt_queue = queue
        self.sent = []
        self.nodes = nodes   # one entry per loop pass: the node executing, or None

    @property
    def last_node_id(self):
        if not self.nodes:
            return None
        return self.nodes[min(self.prompt_queue.tick, len(self.nodes) - 1)]

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data, sid))


def run(timeline, readings, history, nodes=None):
    """Drive _loop one pass per timeline entry; readings[i] = (vram, sys_ram, proc_ram) for read i."""
    queue = FakeQueue(timeline, history)
    server = FakeServer(queue, nodes)
    reads = iter(readings)
    last = {}

    def vram(dev, total):   # read() asks vram first, then system RAM, then process RAM
        last["r"] = next(reads)
        return last["r"][0]
    mp._gpu = lambda: ("dev", 24 << 30, "Fake GPU")
    mp._vram_used = vram
    mp._sys_ram_used = lambda: last["r"][1]
    mp._proc_ram = lambda proc: last["r"][2]

    def sleep(_s):
        queue.tick += 1
        if queue.tick >= len(timeline):
            raise _Stop()
    mp.time.sleep = sleep
    try:
        mp._loop(server)
    except _Stop:
        pass
    return server.sent


def test_one_prompt_reports_its_peaks_once():
    ok = {"status": {"status_str": "success", "messages": []}}
    sent = run(
        timeline=[("p1", "c1"), ("p1", "c1"), ("p1", "c1"), None, None],
        # the start read, then one sample per running pass
        readings=[(1, 10, 100), (1, 10, 100), (5, 30, 200), (3, 50, 150)],
        history={"p1": ok},
    )
    assert len(sent) == 1, sent
    event, data, sid = sent[0]
    assert event == "mpi.memory_peak" and sid == "c1"
    assert data["prompt_id"] == "p1" and data["status"] == "success"
    assert data["start"] == {"vram": 1, "sys_ram": 10, "proc_ram": 100}
    assert data["peak"] == {"vram": 5, "sys_ram": 50, "proc_ram": 200}
    assert data["totals"]["vram"] == 24 << 30 and data["gpu"] == "Fake GPU"


def test_back_to_back_prompts_and_a_failure():
    err = {"status": {"status_str": "error", "messages": [
        ["execution_start", {}], ["execution_error", {"exception_type": "torch.OutOfMemoryError"}]]}}
    ok = {"status": {"status_str": "success", "messages": []}}
    sent = run(
        timeline=[("a", "c1"), ("b", "c2"), None, None],
        readings=[(1, 1, 1), (2, 2, 2), (7, 7, 7), (8, 8, 8)],
        history={"a": err, "b": ok},
    )
    assert [(d["prompt_id"], s) for _, d, s in sent] == [("a", "c1"), ("b", "c2")], sent
    assert sent[0][1]["status"] == "error" and sent[0][1]["exception_type"] == "torch.OutOfMemoryError"
    assert sent[0][1]["peak"]["vram"] == 2
    assert sent[1][1]["peak"]["vram"] == 8


def test_each_node_reports_its_own_peak():
    # The loader's spike is the job's peak; the decode's own, lower peak is still reported.
    ok = {"status": {"status_str": "success", "messages": []}}
    sent = run(
        timeline=[("p1", "c1")] * 4 + [None, None],
        readings=[(1, 10, 100), (1, 10, 300), (1, 10, 250), (1, 10, 180), (1, 10, 210)],
        history={"p1": ok},
        nodes=["3", "3", "9", "9", None],
    )
    data = sent[0][1]
    assert data["peak"]["proc_ram"] == 300
    assert data["stages"] == [
        {"node": "3", "class_type": "UNETLoader", "proc_ram": 300},
        {"node": "9", "class_type": "VAEDecode", "proc_ram": 210},
    ], data["stages"]


def test_no_executing_node_means_no_stages():
    ok = {"status": {"status_str": "success", "messages": []}}
    sent = run(timeline=[("p1", "c1"), None], readings=[(1, 1, 1), (2, 2, 2)], history={"p1": ok})
    assert sent[0][1]["stages"] == []


def test_cpu_engine_has_no_vram():
    p = mp.Probe("x", None, None, 5, 6)
    p.sample(None, 9, 4)
    assert p.peak == {"vram": None, "sys_ram": 9, "proc_ram": 6}


def test_which_nodes_are_samplers():
    # MPI-1960: only the node that runs the steps is judged.
    for c in ("KSampler", "KSamplerAdvanced", "SamplerCustom", "SamplerCustomAdvanced", "MpiStepWindowedSampler",
              "MpiWindowedSampler", "MpiLanPaintKSampler", "LTXVNormalizingSampler", "DramaBoxSampler"):
        assert mp.is_sampler(c), c
    for c in ("KSamplerSelect", "ModelSamplingSD3", "LTXVLatentUpsampler", "SamplerEulerAncestral",
              "MpiVideoSamplingPreview", "UNETLoader", None):
        assert not mp.is_sampler(c), c


def _probe():
    return mp.Probe("p1", "c1", 1, 1, 1, classes={"3": "UNETLoader", "5": "SamplerCustom"})


def test_a_starved_sampler_is_reported_once_after_the_window():
    # The RTX 5080 cliff: one Wan 2.2 step ran 29 min with the GPU waiting on the bus.
    p = _probe()
    t = 0.0
    hits = []
    while t <= mp.STARVED_S + 30:
        hits.append(p.watch_busy(11, "5", now=t))
        t += 1
    found = [h for h in hits if h]
    assert len(found) == 1, found
    assert found[0]["node"] == "5" and found[0]["class_type"] == "SamplerCustom" and found[0]["gpu_busy"] == 11
    assert hits.index(found[0]) >= mp.STARVED_S - 1   # never before the window has passed
    assert p.report({}, {}, None)["starved"] == found[0]


def test_a_busy_sampler_a_loader_and_a_short_dip_never_starve():
    # A normal Wan 2.2 step on the 4060 Ti read 93-100 % busy, weights streaming in or not.
    p = _probe()
    for t in range(0, 400):
        assert p.watch_busy(95, "5", now=float(t)) is None
    # The weights loading in a loader node: idle, but not a sampler.
    p = _probe()
    for t in range(0, 400):
        assert p.watch_busy(0, "3", now=float(t)) is None
    # A sampler idle for a minute (the first step compiling), then busy: the mean stays up.
    p = _probe()
    for t in range(0, 400):
        assert p.watch_busy(0 if t < 60 else 100, "5", now=float(t)) is None
    assert p.report({}, {}, None)["starved"] is None


def test_the_window_restarts_when_the_sampler_changes():
    # Two passes (Wan 2.2's high and low noise): 100 s idle in each is not 200 s in one.
    p = mp.Probe("p1", "c1", 1, 1, 1, classes={"5": "SamplerCustom", "6": "SamplerCustom"})
    for t in range(0, 100):
        assert p.watch_busy(5, "5", now=float(t)) is None
    for t in range(100, 200):
        assert p.watch_busy(5, "6", now=float(t)) is None


def test_the_loop_sends_starved_live_to_the_queuing_client():
    ok = {"status": {"status_str": "success", "messages": []}}
    clock = {"t": 0.0}
    real_monotonic = mp.time.monotonic
    real_reader = mp._gpu_busy_reader
    mp.time.monotonic = lambda: clock["t"]
    mp._gpu_busy_reader = lambda dev: (lambda: 8)
    passes = int(mp.STARVED_S / 5) + 10
    queue = FakeQueue([("p1", "c1")] * passes + [None, None], {"p1": ok})
    server = FakeServer(queue, ["5"] * passes + [None])
    mp._gpu = lambda: ("dev", 24 << 30, "Fake GPU")
    mp._vram_used = lambda dev, total: 1
    mp._sys_ram_used = lambda: 1
    mp._proc_ram = lambda proc: 1

    def sleep(_s):
        clock["t"] += 5
        queue.tick += 1
        if queue.tick >= len(queue.timeline):
            raise _Stop()
    mp.time.sleep = sleep
    try:
        mp._loop(server)
    except _Stop:
        pass
    finally:
        mp.time.monotonic = real_monotonic
        mp._gpu_busy_reader = real_reader
    events = [e for e, _, _ in server.sent]
    assert events == ["mpi.memory_starved", "mpi.memory_peak"], events
    starved = server.sent[0]
    assert starved[2] == "c1" and starved[1]["prompt_id"] == "p1" and starved[1]["node"] == "5"
    assert server.sent[1][1]["starved"]["node"] == "5"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
