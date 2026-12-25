//! OpenTelemetry over OTLP/HTTP: metrics, traces (one trace per turn) and logs. On only when OTEL_EXPORTER_OTLP_ENDPOINT
//! is set (e.g. http://127.0.0.1:4318 for the LGTM stack, deploy/lgtm.sh); otherwise every instrument is a no-op.
//! On standalone iOS builds, provides local stderr + file logging with zero OpenTelemetry dependencies.
#[cfg(not(target_os = "ios"))]
use opentelemetry::logs::{LogRecord, Logger, LoggerProvider, Severity};
#[cfg(not(target_os = "ios"))]
use opentelemetry::metrics::{Counter, Gauge, Histogram, UpDownCounter};
#[cfg(not(target_os = "ios"))]
use opentelemetry::{global, KeyValue};
#[cfg(not(target_os = "ios"))]
use opentelemetry_sdk::logs::{SdkLogger, SdkLoggerProvider};
#[cfg(not(target_os = "ios"))]
use opentelemetry_sdk::metrics::{PeriodicReader, SdkMeterProvider};
#[cfg(not(target_os = "ios"))]
use opentelemetry_sdk::trace::SdkTracerProvider;
#[cfg(not(target_os = "ios"))]
use opentelemetry_sdk::Resource;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[cfg(not(target_os = "ios"))]
pub struct Metrics {
    pub fps: Gauge<f64>,
    pub frame_time: Histogram<f64>,
    pub behind: Gauge<f64>,
    pub viewers: UpDownCounter<i64>,
    pub frames: Counter<u64>,
    pub first_audio: Histogram<f64>,
    pub gap: Histogram<f64>,
    pub asr: Histogram<f64>,
    pub tts_speed: Histogram<f64>,
    pub lipsync_speed: Histogram<f64>,
    pub busy: Counter<f64>,
    npu_mem: Gauge<u64>,
}

#[cfg(not(target_os = "ios"))]
static M: OnceLock<Metrics> = OnceLock::new();
#[cfg(not(target_os = "ios"))]
static LOG: OnceLock<SdkLogger> = OnceLock::new();
static LOG_FILE: OnceLock<Mutex<std::fs::File>> = OnceLock::new();

/// Tee `telemetry::log` output to `path`, creating parent dirs; ignores errors silently.
pub fn set_log_file(path: PathBuf) {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = LOG_FILE.set(Mutex::new(f));
    }
}

#[cfg(not(target_os = "ios"))]
pub fn m() -> &'static Metrics {
    M.get_or_init(|| {
        let m = global::meter("avatar");
        let secs = || vec![0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0];
        let speed = || vec![0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0];
        Metrics {
            fps: m.f64_gauge("avatar.stream.fps").with_description("frames sent per second, per stream (10 s window)").build(),
            frame_time: m.f64_histogram("avatar.stream.frame_time").with_unit("ms").with_description("time to compose, encode and send one frame (budget 40 ms)")
                .with_boundaries(vec![5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 250.0]).build(),
            behind: m.f64_gauge("avatar.stream.behind").with_unit("ms").with_description("how far the stream lags its frame clock").build(),
            viewers: m.i64_up_down_counter("avatar.stream.viewers").build(),
            frames: m.u64_counter("avatar.speech.frames").with_description("speaking frames shown, by lipsync=ok|late").build(),
            first_audio: m.f64_histogram("avatar.turn.first_audio").with_unit("s").with_description("question in to first audio ready").with_boundaries(secs()).build(),
            gap: m.f64_histogram("avatar.turn.gap").with_unit("s").with_description("silence between sentences").with_boundaries(secs()).build(),
            asr: m.f64_histogram("avatar.asr.duration").with_unit("s").with_boundaries(secs()).build(),
            tts_speed: m.f64_histogram("avatar.tts.speed").with_description("audio seconds per compute second").with_boundaries(speed()).build(),
            lipsync_speed: m.f64_histogram("avatar.lipsync.speed").with_description("video seconds per compute second").with_boundaries(speed()).build(),
            busy: m.f64_counter("avatar.device.busy").with_unit("s").with_description("inference time by device and model; rate = utilisation").build(),
            npu_mem: m.u64_gauge("avatar.npu.memory").with_unit("By").with_description("NPU memory allocated (OpenVINO NPU_DEVICE_ALLOC_MEM_SIZE)").build(),
        }
    })
}

/// Seconds spent in one inference on `device` for `model` (NPU utilisation comes from this: the kernel exposes no busy counter).
#[cfg(not(target_os = "ios"))]
pub fn busy(device: &str, model: &'static str, t: Duration) {
    m().busy.add(t.as_secs_f64(), &[KeyValue::new("device", device.to_string()), KeyValue::new("model", model)]);
}

#[cfg(target_os = "ios")]
pub fn busy(_device: &str, _model: &'static str, _t: Duration) {}

/// Print to stderr, append to the log file if set, and with telemetry on send as an OTLP log record.
pub fn log(line: String) {
    eprintln!("{line}");
    if let Some(f) = LOG_FILE.get() {
        if let Ok(mut f) = f.lock() {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
    #[cfg(not(target_os = "ios"))]
    if let Some(l) = LOG.get() {
        let mut r = l.create_log_record();
        r.set_severity_number(Severity::Info);
        r.set_body(line.into());
        l.emit(r);
    }
}

#[macro_export]
macro_rules! log {
    ($($t:tt)*) => { $crate::telemetry::log(format!($($t)*)) };
}

/// Providers to flush on exit.
#[cfg(not(target_os = "ios"))]
pub struct Guard(SdkMeterProvider, SdkTracerProvider, SdkLoggerProvider);

#[cfg(not(target_os = "ios"))]
impl Drop for Guard {
    fn drop(&mut self) {
        let _ = self.0.shutdown();
        let _ = self.1.shutdown();
        let _ = self.2.shutdown();
    }
}

#[cfg(target_os = "ios")]
pub struct Guard;

#[cfg(not(target_os = "ios"))]
pub fn init() -> anyhow::Result<Option<Guard>> {
    if std::env::var("OTEL_EXPORTER_OTLP_ENDPOINT").is_err() {
        return Ok(None);
    }
    let res = Resource::builder().with_service_name("avatar").build();
    let metrics = opentelemetry_otlp::MetricExporter::builder().with_http().build()?;
    let mp = SdkMeterProvider::builder()
        .with_reader(PeriodicReader::builder(metrics).with_interval(Duration::from_secs(5)).build())
        .with_resource(res.clone())
        .build();
    global::set_meter_provider(mp.clone());
    let tp = SdkTracerProvider::builder().with_batch_exporter(opentelemetry_otlp::SpanExporter::builder().with_http().build()?).with_resource(res.clone()).build();
    global::set_tracer_provider(tp.clone());
    let lp = SdkLoggerProvider::builder().with_batch_exporter(opentelemetry_otlp::LogExporter::builder().with_http().build()?).with_resource(res).build();
    let _ = LOG.set(lp.logger("avatar"));
    // NPU memory: polled from the NPU plugin on its own thread (the openvino Core is not Send)
    std::thread::spawn(|| {
        let Ok(core) = openvino::Core::new() else { return };
        let npu = openvino::DeviceType::from("NPU");
        let key = openvino::PropertyKey::Other("NPU_DEVICE_ALLOC_MEM_SIZE".into());
        loop {
            if let Ok(v) = core.get_property(&npu, &key).map(|s| s.trim().parse::<u64>()) {
                m().npu_mem.record(v.unwrap_or(0), &[]);
            }
            std::thread::sleep(Duration::from_secs(5));
        }
    });
    Ok(Some(Guard(mp, tp, lp)))
}

#[cfg(target_os = "ios")]
pub fn init() -> anyhow::Result<Option<Guard>> {
    Ok(None)
}
