"""Per-prompt peak memory, reported to Cubric Studio (MPI-1448).

A daemon thread watches the prompt queue. While a prompt runs it samples this process's RAM,
the system's RAM and the GPU's memory every SAMPLE_S; when the prompt leaves the queue it sends
one `mpi.memory_peak` websocket message to the client that queued it. The app turns those peaks
into the longest clip each model can make on this machine.

Beside the job's peak it reports each node's own peak process RAM (`stages`, Cubric Studio
MPI-1464): a sample is charged to the node executing when it was taken. One job peak cannot tell
loading the weights from making the frames: on MiniMax H3 the load peak sat above every clip up
to 1664x960 x 4 s, so the frames' growth never showed. Per node, each stage is its own line.

It also watches how busy the GPU is while a sampler node runs (Cubric Studio MPI-1960). Under
dynamic VRAM a clip too big for the card does not always run out of memory: its activations
push the weights out and every step streams them back, so one step takes minutes and the GPU
waits on the bus. A normal step keeps the GPU 93-100 % busy even while weights stream in
(RTX 4060 Ti, Wan 2.2 at 1280x720); the cliff ran it ~11 % in spikes (MiniMax H3 at 2K, 12 GB),
and Wan 2.2 at 12 s 1280x720 on an RTX 5080 took 29 min for one step that should take ~3. A
sampler starved that long sends `mpi.memory_starved` once, while it runs, so the app can stop
it and treat it as out of memory. Shared GPU memory is NOT the signal: dynamic VRAM staging
holds ~27 GB there in every job.

No node: it runs for every prompt, so a benchmark and an ordinary job are measured the same way.
The Pod wrapper relays every text frame, so the same message reaches the app from a Pod.
"""
import collections
import threading
import time

import psutil

EVENT = "mpi.memory_peak"
STARVED_EVENT = "mpi.memory_starved"
SAMPLE_S = 0.25   # a VAE decode spike lasts seconds; a quarter second catches it
IDLE_S = 0.5      # how often an idle engine checks for a new prompt
STARVED_S = 120   # a sampler this long below STARVED_PCT busy is on the cliff, not loading
STARVED_PCT = 30

_started = False


def is_sampler(class_type):
    """A node that runs the denoising steps (KSampler, SamplerCustom(Advanced), MpiStepWindowedSampler...).
    Not a sampler picker (KSamplerSelect), a model-sampling patch, or a latent upsampler."""
    c = class_type or ""
    return (c.endswith("Sampler") or c.startswith("SamplerCustom")
            or (c.startswith("KSampler") and not c.endswith("Select")))


def _gpu_busy_reader(dev):
    """A function giving the GPU's busy % now (NVML, nvidia-ml-py ships in the engine), or None."""
    if dev is None or getattr(dev, "type", None) != "cuda":
        return None
    try:
        import pynvml  # type: ignore
        import torch  # type: ignore
        pynvml.nvmlInit()
        # NVML numbers GPUs its own way (CUDA_VISIBLE_DEVICES does not apply), so match the bus:
        # reading the wrong, idle card would call every job starved.
        props = torch.cuda.get_device_properties(dev)
        bus = getattr(props, "pci_bus_id", None)
        if bus is not None:
            dom, slot = getattr(props, "pci_domain_id", 0), getattr(props, "pci_device_id", 0)
            handle = pynvml.nvmlDeviceGetHandleByPciBusId(f"{dom:08x}:{bus:02x}:{slot:02x}.0".encode())
        elif pynvml.nvmlDeviceGetCount() == 1:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        else:
            return None
        pynvml.nvmlDeviceGetUtilizationRates(handle)
    except Exception:
        return None

    def read():
        try:
            return int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
        except Exception:
            return None
    return read


def _gpu():
    """(device, total bytes, name) of the GPU ComfyUI runs on, or (None, 0, None) on a CPU engine."""
    import comfy.model_management as mm  # type: ignore
    dev = mm.get_torch_device()
    if getattr(dev, "type", "cpu") == "cpu":
        return None, 0, None
    name = None
    if dev.type == "cuda":
        import torch  # type: ignore
        name = torch.cuda.get_device_name(dev)
    return dev, int(mm.get_total_memory(dev)), name


def _vram_used(dev, total):
    """Bytes of GPU memory taken: ComfyUI's own free figure counts torch's reserved-but-idle cache as free."""
    import comfy.model_management as mm  # type: ignore
    return total - int(mm.get_free_memory(dev))


def _proc_ram(proc):
    """This process's memory: private bytes on Windows (what the page file must back), RSS elsewhere."""
    mi = proc.memory_info()
    return int(getattr(mi, "private", mi.rss))


def _sys_ram_used():
    vm = psutil.virtual_memory()
    return int(vm.total - vm.available)


class Probe:
    """One running prompt's peaks. Pure bookkeeping, so tests drive it without an engine."""

    def __init__(self, prompt_id, client_id, vram_used, sys_ram, proc_ram, classes=None):
        self.prompt_id = prompt_id
        self.client_id = client_id
        self.classes = classes or {}   # node id -> class_type, from the queued prompt
        self.stages = {}               # node id -> peak proc_ram while it ran, in run order
        self.t0 = time.monotonic()
        self.start = {"vram": vram_used, "sys_ram": sys_ram, "proc_ram": proc_ram}
        self.peak = dict(self.start)
        self.samples = 0
        self._busy = collections.deque()   # (time, busy %) while the current sampler node runs
        self._busy_node = None
        self.starved = None                # set once: {"node", "class_type", "seconds", "gpu_busy"}

    def watch_busy(self, busy, node, now=None):
        """Feed one GPU busy % reading. Returns the starved record the first time the running
        sampler node has spent STARVED_S below STARVED_PCT on average, else None."""
        if self.starved is not None or busy is None or node is None or not is_sampler(self.classes.get(node)):
            self._busy.clear()
            self._busy_node = None
            return None
        now = time.monotonic() if now is None else now
        if node != self._busy_node:
            self._busy.clear()
            self._busy_node = node
        self._busy.append((now, busy))
        while self._busy and now - self._busy[0][0] > STARVED_S:
            self._busy.popleft()
        # The window must have spanned STARVED_S of this node's run: a node that just started
        # (weights loading, the first step compiling) has not had the time to be judged.
        if now - self._busy[0][0] < STARVED_S - SAMPLE_S * 4:
            return None
        mean = sum(b for _, b in self._busy) / len(self._busy)
        if mean >= STARVED_PCT:
            return None
        self.starved = {"node": node, "class_type": self.classes.get(node),
                        "seconds": round(now - self.t0, 1), "gpu_busy": round(mean, 1)}
        return self.starved

    def sample(self, vram_used, sys_ram, proc_ram, node=None):
        self.samples += 1
        if node is not None and proc_ram is not None and proc_ram > self.stages.get(node, -1):
            self.stages[node] = proc_ram
        for key, val in (("vram", vram_used), ("sys_ram", sys_ram), ("proc_ram", proc_ram)):
            if val is not None and (self.peak[key] is None or val > self.peak[key]):
                self.peak[key] = val

    def report(self, history_entry, totals, gpu_name):
        status = (history_entry or {}).get("status") or {}
        exc = None
        for kind, data in status.get("messages") or []:
            if kind == "execution_error":
                exc = (data or {}).get("exception_type")
        return {
            "prompt_id": self.prompt_id,
            "status": status.get("status_str"),      # "success" | "error" | None (interrupted / unknown)
            "exception_type": exc,
            "seconds": round(time.monotonic() - self.t0, 2),
            "samples": self.samples,
            "start": self.start,
            "peak": self.peak,
            "stages": [{"node": n, "class_type": self.classes.get(n), "proc_ram": v} for n, v in self.stages.items()],
            "totals": totals,
            "gpu": gpu_name,
            "starved": self.starved,
        }


def _running(queue):
    """(prompt_id, client_id, {node id: class_type}) of the prompt executing now, or None."""
    with queue.mutex:
        items = list(queue.currently_running.values())
    if not items:
        return None
    item = items[0]
    prompt = item[2] if isinstance(item[2], dict) else {}
    classes = {str(k): v.get("class_type") for k, v in prompt.items() if isinstance(v, dict)}
    return item[1], (item[3] or {}).get("client_id"), classes


def _loop(server):
    proc = psutil.Process()
    dev, vram_total, gpu_name = _gpu()
    gpu_busy = _gpu_busy_reader(dev)
    totals = {"ram": int(psutil.virtual_memory().total), "vram": vram_total}

    def read():
        vram = _vram_used(dev, vram_total) if dev is not None else None
        return vram, _sys_ram_used(), _proc_ram(proc)

    cur = None
    while True:
        queue = getattr(server, "prompt_queue", None)
        now = _running(queue) if queue is not None else None
        if cur is not None and (now is None or now[0] != cur.prompt_id):
            entry = queue.get_history(prompt_id=cur.prompt_id).get(cur.prompt_id)
            server.send_sync(EVENT, cur.report(entry, totals, gpu_name), cur.client_id)
            cur = None
        if cur is None and now is not None:
            cur = Probe(now[0], now[1], *read(), classes=now[2])
        if cur is not None:
            # ComfyUI sets this as each node starts executing (execution.py), None between prompts.
            node = getattr(server, "last_node_id", None)
            node = None if node is None else str(node)
            cur.sample(*read(), node=node)
            if gpu_busy is not None:
                starved = cur.watch_busy(gpu_busy(), node)
                if starved is not None:
                    server.send_sync(STARVED_EVENT, {"prompt_id": cur.prompt_id, **starved}, cur.client_id)
        time.sleep(SAMPLE_S if cur is not None else IDLE_S)


def start():
    """Start the sampler once per engine process."""
    global _started
    if _started:
        return
    _started = True
    from server import PromptServer  # type: ignore
    threading.Thread(target=_loop, args=(PromptServer.instance,), name="mpi-memory-probe", daemon=True).start()
