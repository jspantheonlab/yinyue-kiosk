# Host and process metrics for the kiosk, sent over OTLP every 5 s: CPU and memory of the server, the TTS service and
# Chromium; P-core vs E-core load; iGPU engine time per process (DRM fdinfo); NPU powered time and memory (sysfs/debugfs
# have no NPU busy counter on this kernel: NPU busy time comes from the server's avatar.device.busy metric).
# usage: OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 host_metrics.py
import glob, os, time

HZ = os.sysconf("SC_CLK_TCK")
PAGE = os.sysconf("SC_PAGE_SIZE")
ROLES = {"server": "target/release/avatar", "tts": "api_v2.py", "chromium": "chrom"}
CORES = {"P": range(0, 8), "E": range(8, 20)}
NPU = glob.glob("/sys/bus/pci/drivers/intel_vpu/0000:*/power/runtime_active_time")


def pids(pat):
    out = []
    for d in glob.glob("/proc/[0-9]*"):
        try:
            if pat in open(d + "/cmdline").read().replace("\0", " ") and int(d[6:]) != os.getpid():
                out.append(int(d[6:]))
        except OSError:
            pass
    return out


def proc_stat(pid):
    """(cpu seconds, rss MB, {engine: busy ns}) of one process; engine time from DRM fdinfo (iGPU)."""
    f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
    cpu, rss = (int(f[11]) + int(f[12])) / HZ, int(f[21]) * PAGE / 2**20
    eng, seen = {}, set()
    for fd in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:
            info = dict(l.split(":", 1) for l in open(fd) if ":" in l)
        except OSError:
            continue
        cid = (info.get("drm-driver", "").strip(), info.get("drm-client-id", "").strip())
        if not cid[0] or cid in seen:
            continue
        seen.add(cid)
        for k, v in info.items():
            if k.startswith("drm-engine-") and v.strip().endswith("ns"):
                key = f"{cid[0]}-{k[11:]}"
                eng[key] = eng.get(key, 0) + int(v.split()[0])
    return cpu, rss, eng


def roles():
    """{role: (cpu s, rss MB, {engine: ns})} summed over each role's processes."""
    s = {}
    for name, pat in ROLES.items():
        cpu = rss = 0.0; eng = {}
        for p in pids(pat):
            try:
                c, r, e = proc_stat(p)
            except OSError:
                continue
            cpu += c; rss += r
            for k, v in e.items():
                eng[k] = eng.get(k, 0) + v
        s[name] = (cpu, rss, eng)
    return s


def core_busy():
    """{P|E: busy cpu seconds} from /proc/stat."""
    out = {g: 0.0 for g in CORES}
    for l in open("/proc/stat"):
        if l.startswith("cpu") and l[3].isdigit():
            f = l.split(); n = int(f[0][3:]); v = list(map(int, f[1:]))
            for g, r in CORES.items():
                if n in r:
                    out[g] += (sum(v[:8]) - v[3] - v[4]) / HZ  # all but idle and iowait
    return out


if __name__ == "__main__":
    from opentelemetry import metrics
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.metrics import CallbackOptions, Observation
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource

    reader = PeriodicExportingMetricReader(OTLPMetricExporter(), export_interval_millis=5000)
    metrics.set_meter_provider(MeterProvider(resource=Resource.create({"service.name": "kiosk-host"}), metric_readers=[reader]))
    m = metrics.get_meter("kiosk-host")
    snap = {"t": 0, "r": {}}

    def r():  # one /proc walk per export, shared by the callbacks below
        if time.time() - snap["t"] > 2:
            snap["r"], snap["t"] = roles(), time.time()
        return snap["r"]

    m.create_observable_counter("kiosk.process.cpu", [lambda o: [Observation(v[0], {"role": k}) for k, v in r().items()]], unit="s",
                                description="CPU seconds by role; rate = cores used")
    m.create_observable_gauge("kiosk.process.memory", [lambda o: [Observation(v[1] * 2**20, {"role": k}) for k, v in r().items()]], unit="By")
    m.create_observable_counter("kiosk.gpu.busy", [lambda o: [Observation(ns / 1e9, {"role": k, "engine": e}) for k, v in r().items() for e, ns in v[2].items()]],
                                unit="s", description="iGPU engine time by role; rate = engine utilisation")
    m.create_observable_counter("kiosk.cores.busy", [lambda o: [Observation(v, {"cores": g}) for g, v in core_busy().items()]], unit="s",
                                description="busy CPU seconds on P-cores (0-7) and E-cores (8-19)")
    m.create_observable_counter("kiosk.npu.powered", [lambda o: [Observation(int(open(f).read()) / 1000) for f in NPU]], unit="s",
                                description="time the NPU was powered up (runtime PM); rate = share of time awake")
    m.create_observable_gauge("kiosk.load1", [lambda o: [Observation(os.getloadavg()[0])]])
    m.create_observable_gauge("kiosk.memory.available", [lambda o: [Observation(int(open("/proc/meminfo").read().split("MemAvailable:")[1].split()[0]) * 1024)]], unit="By")
    while True:
        time.sleep(3600)
