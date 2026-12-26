//! Startup prerequisite and environment diagnostics grouped into Hardware, Models & Assets,
//! and Connections: OpenVINO runtime & smart device selection, Metal GPU detection, RAM, audio
//! devices, writable model cache, required models/assets/voice files, web kiosk port, and
//! external service / model-hub reachability probes.
use crate::bundle;
use cpal::traits::{DeviceTrait, HostTrait};
#[cfg(not(target_os = "ios"))]
use std::net::{IpAddr, TcpListener, UdpSocket};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
#[cfg(not(target_os = "ios"))]
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Category {
    Hardware,
    Models,
    Connections,
}

impl Category {
    pub const ALL: [Category; 3] = [Category::Hardware, Category::Models, Category::Connections];

    pub fn label(self) -> &'static str {
        match self {
            Category::Hardware => "Hardware",
            Category::Models => "Models & Assets",
            Category::Connections => "Connections",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Category::Hardware => "Hardware",
            Category::Models => "Models",
            Category::Connections => "Connections",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Warn,
    Fail,
}

#[derive(Clone, Debug)]
pub struct Check {
    pub category: Category,
    pub name: &'static str,
    pub status: Status,
    pub detail: String,
    pub hint: Option<String>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Set true when re-checking from inside a running app whose web server already owns `PORT`.
    #[allow(dead_code)]
    pub web_serving: bool,
}

#[derive(Clone, Debug)]
pub struct Devices {
    #[allow(dead_code)]
    pub available: Vec<String>,
    pub ov: String,
    pub llm: String,
    pub asr: String,
    pub sr: Option<(String, String)>,
    pub cache_dir: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub checks: Vec<Check>,
    pub devices: Devices,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.checks.iter().all(|c| c.status != Status::Fail)
    }

    pub fn warnings(&self) -> usize {
        self.checks.iter().filter(|c| c.status == Status::Warn).count()
    }

    pub fn failures(&self) -> usize {
        self.checks.iter().filter(|c| c.status == Status::Fail).count()
    }

    pub fn print(&self) {
        crate::log!("=== 銀月 (Yinyue) prerequisite check ===");
        for cat in Category::ALL {
            let group: Vec<&Check> = self.checks.iter().filter(|c| c.category == cat).collect();
            if group.is_empty() {
                continue;
            }
            crate::log!("-- {} --", cat.label());
            for c in group {
                let tag = match c.status {
                    Status::Ok => " OK ",
                    Status::Warn => "WARN",
                    Status::Fail => "FAIL",
                };
                crate::log!("[{tag}] {}: {}", c.name, c.detail);
                if let Some(h) = &c.hint {
                    crate::log!("       hint: {h}");
                }
            }
        }
        let fails = self.failures();
        let warns = self.warnings();
        let oks = self.checks.len().saturating_sub(warns + fails);
        crate::log!("=== summary: {oks} ok, {warns} warn, {fails} fail ===");
    }
}

/// Count `(ok, warn, fail)` entries for one category across any slice of checks (works while checks stream in).
pub fn category_counts(checks: &[Check], category: Category) -> (usize, usize, usize) {
    let (mut ok, mut warn, mut fail) = (0, 0, 0);
    for c in checks.iter().filter(|c| c.category == category) {
        match c.status {
            Status::Ok => ok += 1,
            Status::Warn => warn += 1,
            Status::Fail => fail += 1,
        }
    }
    (ok, warn, fail)
}

#[cfg(not(target_os = "ios"))]
const MIN_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
#[cfg(target_os = "ios")]
const MIN_RAM_BYTES: u64 = 6 * 1024 * 1024 * 1024; // 8 GB on iPhone 15 Pro Max / iPhone Duo
const PROBE_TIMEOUT: Duration = Duration::from_millis(1500);

#[cfg(any(not(target_os = "ios"), test))]
fn match_device(target: &str, available: &[String]) -> Option<String> {
    if let Some(d) = available.iter().find(|a| a.eq_ignore_ascii_case(target)) {
        return Some(d.clone());
    }
    available
        .iter()
        .find(|a| a.len() > target.len() && a[..target.len()].eq_ignore_ascii_case(target) && a.as_bytes()[target.len()] == b'.')
        .cloned()
}

/// Resolve a requested OpenVINO device (`"AUTO"`, empty, exact match, or prefix like `"GPU"` -> `"GPU.0"`),
/// falling back gracefully to the best available device in `prefer` (or `"CPU"`) with a warning string.
#[cfg(any(not(target_os = "ios"), test))]
pub fn resolve_device(requested: &str, available: &[String], prefer: &[&str]) -> (String, Option<String>) {
    let req = requested.trim();
    let best = || -> String {
        for p in prefer {
            if let Some(d) = match_device(p, available) {
                return d;
            }
        }
        available.first().cloned().unwrap_or_else(|| "CPU".into())
    };
    if req.is_empty() || req.eq_ignore_ascii_case("AUTO") {
        return (best(), None);
    }
    if let Some(d) = match_device(req, available) {
        return (d, None);
    }
    let fb = best();
    let avail = if available.is_empty() { "none".into() } else { available.join(", ") };
    (fb.clone(), Some(format!("requested {req} not available ({avail}); falling back to {fb}")))
}

fn non_empty_file(p: &Path) -> bool {
    std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn probe_writable_dir(dir: &Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(format!(".probe-{}", std::process::id()));
    if std::fs::write(&probe, b"").is_ok() {
        let _ = std::fs::remove_file(&probe);
        true
    } else {
        false
    }
}

#[cfg(any(not(target_os = "ios"), test))]
fn parse_endpoint(url: &str, allow_https: bool) -> Result<(String, u16), String> {
    let (default_port, rest) = if let Some(r) = url.strip_prefix("http://") {
        (80u16, r)
    } else if allow_https {
        if let Some(r) = url.strip_prefix("https://") {
            (443u16, r)
        } else {
            return Err("must start with http:// or https://".into());
        }
    } else {
        return Err("must start with http://".into());
    };
    let authority = rest.split('/').next().unwrap_or("");
    let authority = authority.rsplit('@').next().unwrap_or(authority);
    if authority.is_empty() {
        return Err("missing host in URL".into());
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let (host, tail) = bracketed.split_once(']').ok_or_else(|| "unclosed IPv6 bracket".to_string())?;
        if host.is_empty() {
            return Err("empty IPv6 host".into());
        }
        let port = if let Some(p) = tail.strip_prefix(':') {
            p.parse::<u16>().map_err(|_| format!("invalid port in {authority}"))?
        } else if tail.is_empty() {
            default_port
        } else {
            return Err(format!("invalid authority {authority}"));
        };
        Ok((host.to_string(), port))
    } else if let Some((host, p)) = authority.rsplit_once(':') {
        if host.is_empty() {
            return Err(format!("missing host in {authority}"));
        }
        let port = p.parse::<u16>().map_err(|_| format!("invalid port in {authority}"))?;
        Ok((host.to_string(), port))
    } else {
        Ok((authority.to_string(), default_port))
    }
}

fn probe_tcp(host: &str, port: u16, timeout: Duration) -> Result<u128, String> {
    let t0 = Instant::now();
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("DNS lookup failed: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no addresses resolved for {host}"));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(_) => return Ok(t0.elapsed().as_millis()),
            Err(e) => last_err = Some(e),
        }
    }
    Err(last_err.map_or_else(|| "connection failed".into(), |e| e.to_string()))
}

#[cfg(any(not(target_os = "ios"), test))]
fn check_endpoint(name: &'static str, env_var: &'static str, url: &str, required: bool, allow_https: bool) -> Check {
    let fail_status = if required { Status::Fail } else { Status::Warn };
    match parse_endpoint(url.trim(), allow_https) {
        Err(msg) => Check {
            category: Category::Connections,
            name,
            status: fail_status,
            detail: format!("{env_var} invalid ({msg})"),
            hint: Some(format!("Set a valid {env_var} or unset it to disable")),
        },
        Ok((host, port)) => match probe_tcp(&host, port, PROBE_TIMEOUT) {
            Ok(ms) => Check {
                category: Category::Connections,
                name,
                status: Status::Ok,
                detail: format!("{host}:{port} reachable ({ms} ms)"),
                hint: None,
            },
            Err(e) => Check {
                category: Category::Connections,
                name,
                status: fail_status,
                detail: format!("{host}:{port} unreachable ({e})"),
                hint: Some(if required {
                    format!("Start the service at {url} or unset {env_var} to use local inference")
                } else {
                    format!("Start the collector at {url} or unset {env_var}")
                }),
            },
        },
    }
}

/// Non-blocking best-effort LAN IP lookup (UDP `connect` sends zero packets).
#[cfg(not(target_os = "ios"))]
fn local_lan_ip() -> Option<IpAddr> {
    let sock = UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("8.8.8.8:80").ok()?;
    let ip = sock.local_addr().ok()?.ip();
    (!ip.is_loopback() && !ip.is_unspecified()).then_some(ip)
}

#[cfg(not(target_os = "ios"))]
fn check_w2l(xml_path: &str) -> Check {
    let xml = Path::new(xml_path);
    let bin = xml.with_extension("bin");
    let mut missing = Vec::new();
    if !non_empty_file(xml) {
        missing.push(xml.display().to_string());
    }
    if !non_empty_file(&bin) {
        missing.push(bin.display().to_string());
    }
    if missing.is_empty() {
        Check { category: Category::Models, name: "Wav2Lip model", status: Status::Ok, detail: xml_path.into(), hint: None }
    } else {
        Check {
            category: Category::Models,
            name: "Wav2Lip model",
            status: Status::Fail,
            detail: format!("missing {}", missing.join(", ")),
            hint: Some("Run ./deploy/fetch.sh or set W2L_MODEL".into()),
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn check_llm(dir_path: &str) -> Check {
    let dir = Path::new(dir_path);
    if dir.is_dir() && (non_empty_file(&dir.join("openvino_model.xml")) || non_empty_file(&dir.join("openvino_language_model.xml"))) {
        Check { category: Category::Models, name: "LLM model", status: Status::Ok, detail: dir_path.into(), hint: None }
    } else {
        Check {
            category: Category::Models,
            name: "LLM model",
            status: Status::Fail,
            detail: format!("missing openvino_model.xml (or openvino_language_model.xml) in {dir_path}"),
            hint: Some("Run ./deploy/fetch.sh or set LLM_MODEL".into()),
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn default_asr_model() -> String {
    if let Ok(v) = std::env::var("ASR_MODEL") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    if crate::asr::SenseVoice::is_model_dir("models/sensevoice-small-int8-ov") {
        "models/sensevoice-small-int8-ov".into()
    } else {
        "models/whisper-small-int8-ov".into()
    }
}

#[cfg(not(target_os = "ios"))]
fn check_asr(dir_path: &str) -> Check {
    let asr_url = crate::env("ASR_URL", "");
    if !asr_url.trim().is_empty() {
        return if asr_url.trim().starts_with("http://") {
            Check {
                category: Category::Models,
                name: "ASR model",
                status: Status::Ok,
                detail: format!("external service ({asr_url})"),
                hint: None,
            }
        } else {
            Check {
                category: Category::Models,
                name: "ASR model",
                status: Status::Fail,
                detail: "ASR_URL must start with http://".into(),
                hint: Some("Set ASR_URL=http://127.0.0.1:9890/asr".into()),
            }
        };
    }
    if crate::asr::SenseVoice::is_model_dir(dir_path) {
        return Check {
            category: Category::Models,
            name: "ASR model",
            status: Status::Ok,
            detail: format!("SenseVoiceSmall INT8 ({dir_path})"),
            hint: None,
        };
    }
    let dir = Path::new(dir_path);
    if dir.is_dir() && non_empty_file(&dir.join("openvino_encoder_model.xml")) {
        Check {
            category: Category::Models,
            name: "ASR model",
            status: Status::Ok,
            detail: format!("Whisper ({dir_path})"),
            hint: None,
        }
    } else {
        Check {
            category: Category::Models,
            name: "ASR model",
            status: Status::Fail,
            detail: format!("missing SenseVoice or Whisper model in {dir_path}"),
            hint: Some("Run ./deploy/fetch.sh or set ASR_MODEL / ASR_URL".into()),
        }
    }
}

#[cfg(not(target_os = "ios"))]
fn check_vad() -> Check {
    let path = crate::env("VAD_MODEL", "models/silero_vad.xml");
    if path.trim().is_empty() {
        Check {
            category: Category::Models,
            name: "Voice activity",
            status: Status::Ok,
            detail: "energy RMS (VAD_MODEL disabled)".into(),
            hint: None,
        }
    } else {
        let xml = Path::new(&path);
        let bin = xml.with_extension("bin");
        if non_empty_file(xml) && non_empty_file(&bin) {
            Check {
                category: Category::Models,
                name: "Voice activity",
                status: Status::Ok,
                detail: format!("Silero VAD v5 ({path})"),
                hint: None,
            }
        } else {
            Check {
                category: Category::Models,
                name: "Voice activity",
                status: Status::Warn,
                detail: format!("missing {path} (.xml/.bin); using energy RMS fallback"),
                hint: Some("Run ./deploy/fetch.sh to download Silero VAD v5".into()),
            }
        }
    }
}

fn check_avatar(json_path: &str) -> Check {
    let fail = |detail: String| Check {
        category: Category::Models,
        name: "Avatar",
        status: Status::Fail,
        detail,
        hint: Some("Set AVATAR to a valid avatar JSON (e.g. assets/fox9.json)".into()),
    };
    let text = match std::fs::read_to_string(json_path) {
        Ok(t) => t,
        Err(e) => return fail(format!("cannot read {json_path}: {e}")),
    };
    let meta: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => return fail(format!("invalid JSON in {json_path}: {e}")),
    };
    let dir = Path::new(json_path).parent().unwrap_or_else(|| Path::new("."));
    if let Some(pat) = meta["frames"].as_str() {
        let count = meta["count"].as_u64().unwrap_or(0) as usize;
        let boxes = meta["boxes"].as_array().map_or(0, Vec::len);
        if count == 0 || boxes != count {
            return fail(format!("{json_path}: count ({count}) and boxes ({boxes}) mismatch"));
        }
        let first = dir.join(pat.replace("%04d", "0001"));
        if !non_empty_file(&first) {
            return fail(format!("missing first frame {}", first.display()));
        }
        if let Some(alpha) = meta["alpha"].as_str() {
            let first_a = dir.join(alpha.replace("%04d", "0001"));
            if !non_empty_file(&first_a) {
                return fail(format!("missing first alpha mask {}", first_a.display()));
            }
        }
        Check {
            category: Category::Models,
            name: "Avatar",
            status: Status::Ok,
            detail: format!("{json_path} ({count} frames)"),
            hint: None,
        }
    } else if let Some(img) = meta["image"].as_str() {
        let valid_box = meta["box"].as_array().is_some_and(|b| b.len() == 4);
        if !valid_box {
            return fail(format!("{json_path}: missing 4-element face box"));
        }
        let p = dir.join(img);
        if !non_empty_file(&p) {
            return fail(format!("missing avatar image {}", p.display()));
        }
        Check {
            category: Category::Models,
            name: "Avatar",
            status: Status::Ok,
            detail: format!("{json_path} (still image)"),
            hint: None,
        }
    } else {
        fail(format!("{json_path}: expected \"frames\" or \"image\" field"))
    }
}

fn check_voice_ref(wav_path: &str) -> Vec<String> {
    let wav = Path::new(wav_path);
    let txt = wav.with_extension("txt");
    let mut missing = Vec::new();
    if !non_empty_file(wav) {
        missing.push(wav.display().to_string());
    }
    if !non_empty_file(&txt) {
        missing.push(txt.display().to_string());
    }
    missing
}

#[cfg(not(target_os = "ios"))]
fn check_tts_model(dir_path: &str, voice_wav: &str) -> Check {
    let dir = Path::new(dir_path);
    let has_xml = dir.is_dir()
        && std::fs::read_dir(dir)
            .ok()
            .is_some_and(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "xml") && non_empty_file(&e.path())));
    if !has_xml {
        return Check {
            category: Category::Models,
            name: "Voice / TTS",
            status: Status::Fail,
            detail: format!("no TTS_URL and no OpenVINO TTS model in {dir_path}"),
            hint: Some("Run ./deploy/fetch.sh, set TTS_URL, or set TTS_MODEL".into()),
        };
    }
    if dir.join("openvino_talker_model.xml").is_file() {
        let missing = check_voice_ref(voice_wav);
        if !missing.is_empty() {
            return Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Fail,
                detail: format!("missing voice reference: {}", missing.join(", ")),
                hint: Some("Provide VOICE ref .wav and matching .txt transcript".into()),
            };
        }
    }
    Check {
        category: Category::Models,
        name: "Voice / TTS",
        status: Status::Ok,
        detail: format!("OpenVINO TTS ({dir_path})"),
        hint: None,
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_meminfo_bytes(content: &str) -> Option<u64> {
    let line = content.lines().find(|l| l.starts_with("MemTotal:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kb.checked_mul(1024)
}

#[cfg(target_os = "macos")]
fn system_ram_bytes() -> Option<u64> {
    let out = std::process::Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok().filter(|&b| b > 0)
}

#[cfg(target_os = "linux")]
fn system_ram_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|s| parse_meminfo_bytes(&s))
}

#[cfg(windows)]
fn system_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `st` has `dw_length = size_of::<MemoryStatusEx>()` as required by Win32.
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    (ok != 0 && st.ull_total_phys > 0).then_some(st.ull_total_phys)
}

#[cfg(target_os = "ios")]
fn system_ram_bytes() -> Option<u64> {
    let mut mem: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a standard Darwin sysctl returning a 64-bit byte count.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut mem as *mut u64).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    (rc == 0 && mem > 0).then_some(mem)
}

#[cfg(not(any(target_os = "macos", target_os = "ios", target_os = "linux", windows)))]
fn system_ram_bytes() -> Option<u64> {
    None
}

/// Run all startup prerequisite checks for `avatar` and compute the resolved inference device plan.
#[allow(dead_code)]
pub fn run(avatar: &str) -> Report {
    run_streaming(avatar, Options::default(), |_| {})
}

/// Standalone 100% offline iOS preflight checks (iPhone 15 Pro Max / iPhone Duo):
/// checks Apple Metal GPU, RAM, CoreAudio, writable `Documents/models/`, bundled/downloaded
/// Wav2Lip + Qwen3 + Qwen3-TTS + Whisper-tiny weights, and model-hub reachability if any weight is missing.
#[cfg(target_os = "ios")]
pub fn run_streaming(avatar: &str, _opts: Options, mut on_check: impl FnMut(&Check)) -> Report {
    let mut checks = Vec::new();
    let mut push = |c: Check| {
        on_check(&c);
        checks.push(c);
    };

    // ==================== 1. HARDWARE ====================
    let dev = crate::metal::metal_device();
    let dev_name = if dev.is_metal() {
        push(Check {
            category: Category::Hardware,
            name: "Apple Metal GPU",
            status: Status::Ok,
            detail: "Metal GPU ready (Wav2Lip + Qwen3 + Qwen3-TTS + Whisper)".into(),
            hint: None,
        });
        "Metal".to_string()
    } else {
        push(Check {
            category: Category::Hardware,
            name: "Apple Metal GPU",
            status: Status::Warn,
            detail: "iOS Simulator CPU fallback (slow; run on physical iPhone for Metal GPU)".into(),
            hint: Some("Deploy to iPhone 15 Pro Max or iPhone Duo for full Metal acceleration".into()),
        });
        "CPU".to_string()
    };

    match system_ram_bytes() {
        Some(bytes) => {
            let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if bytes < MIN_RAM_BYTES {
                push(Check {
                    category: Category::Hardware,
                    name: "Device RAM",
                    status: Status::Warn,
                    detail: format!("{gb:.1} GB (8 GB recommended for full offline stack)"),
                    hint: Some("Close background apps if iOS terminates the process under memory pressure".into()),
                });
            } else {
                push(Check {
                    category: Category::Hardware,
                    name: "Device RAM",
                    status: Status::Ok,
                    detail: format!("{gb:.1} GB unified memory"),
                    hint: None,
                });
            }
        }
        None => push(Check {
            category: Category::Hardware,
            name: "Device RAM",
            status: Status::Warn,
            detail: "unable to query hw.memsize".into(),
            hint: None,
        }),
    }

    crate::native::configure_ios_audio_session();
    let host = cpal::default_host();
    match host.default_output_device().and_then(|d| d.default_output_config().ok().map(|c| (d, c))) {
        Some((dev, cfg)) => {
            let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "iPhone Speaker".into());
            push(Check {
                category: Category::Hardware,
                name: "Audio output",
                status: Status::Ok,
                detail: format!("{name} ({} Hz, {} ch)", cfg.sample_rate(), cfg.channels()),
                hint: None,
            });
        }
        None => push(Check {
            category: Category::Hardware,
            name: "Audio output",
            status: Status::Warn,
            detail: "audio output unavailable; running silent".into(),
            hint: None,
        }),
    }
    match host.default_input_device().and_then(|d| d.default_input_config().ok().map(|c| (d, c))) {
        Some((dev, cfg)) => {
            let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "iPhone Microphone".into());
            push(Check {
                category: Category::Hardware,
                name: "Audio input",
                status: Status::Ok,
                detail: format!("{name} ({} Hz, {} ch)", cfg.sample_rate(), cfg.channels()),
                hint: None,
            });
        }
        None => push(Check {
            category: Category::Hardware,
            name: "Audio input",
            status: Status::Warn,
            detail: "microphone unavailable; type messages or grant permission".into(),
            hint: Some("Settings > Privacy & Security > Microphone > 銀月".into()),
        }),
    }

    let models_dir = bundle::data_dir().join("models");
    if probe_writable_dir(&models_dir) {
        push(Check {
            category: Category::Hardware,
            name: "Model storage",
            status: Status::Ok,
            detail: "Documents/models (Files.app & Finder File Sharing enabled)".into(),
            hint: None,
        });
    } else {
        push(Check {
            category: Category::Hardware,
            name: "Model storage",
            status: Status::Fail,
            detail: format!("{} is not writable", models_dir.display()),
            hint: Some("Check available iPhone storage space (~3.5 GB free recommended)".into()),
        });
    }

    // ==================== 2. MODELS & ASSETS ====================
    let w2l = bundle::resolve_model_path(&crate::env("METAL_W2L_MODEL", crate::metal_lipsync::DEFAULT_W2L_SAFETENSORS));
    if non_empty_file(&w2l) {
        push(Check {
            category: Category::Models,
            name: "Wav2Lip model",
            status: Status::Ok,
            detail: format!("Metal FP16 safetensors ({})", w2l.file_name().unwrap_or_default().to_string_lossy()),
            hint: None,
        });
    } else {
        push(Check {
            category: Category::Models,
            name: "Wav2Lip model",
            status: Status::Fail,
            detail: "missing models/wav2lip_gan.safetensors (70 MB)".into(),
            hint: Some("Tap 'Download Offline Models' below to fetch it".into()),
        });
    }

    let gguf = bundle::resolve_model_path(&crate::env("METAL_LLM_MODEL", crate::metal::DEFAULT_LLM_GGUF));
    let tok = bundle::resolve_model_path(&crate::env("METAL_LLM_TOKENIZER", crate::metal::DEFAULT_LLM_TOKENIZER));
    if non_empty_file(&gguf) && non_empty_file(&tok) {
        push(Check {
            category: Category::Models,
            name: "LLM model",
            status: Status::Ok,
            detail: "Qwen3-1.7B Q4_K_M (on-device Metal)".into(),
            hint: None,
        });
    } else {
        push(Check {
            category: Category::Models,
            name: "LLM model",
            status: Status::Fail,
            detail: "missing Qwen3-1.7B-Q4_K_M.gguf or tokenizer (~1.1 GB)".into(),
            hint: Some("Tap 'Download Offline Models' below or copy via iOS Files / Finder".into()),
        });
    }

    let asr_dir = bundle::resolve_model_path(&crate::env("METAL_ASR_MODEL", crate::metal_asr::DEFAULT_WHISPER_DIR));
    if non_empty_file(&asr_dir.join("model.safetensors"))
        && non_empty_file(&asr_dir.join("config.json"))
        && non_empty_file(&asr_dir.join("tokenizer.json"))
    {
        push(Check {
            category: Category::Models,
            name: "ASR model",
            status: Status::Ok,
            detail: "Whisper-tiny multilingual (on-device Metal)".into(),
            hint: None,
        });
    } else {
        push(Check {
            category: Category::Models,
            name: "ASR model",
            status: Status::Fail,
            detail: "missing models/whisper-tiny weights (~151 MB)".into(),
            hint: Some("Tap 'Download Offline Models' below".into()),
        });
    }

    let tts_dir = bundle::resolve_model_path(&crate::env("METAL_TTS_MODEL", crate::metal::DEFAULT_TTS_DIR));
    let voice_wav = crate::env("VOICE", "assets/voice/ref.wav");
    let missing_ref = check_voice_ref(&voice_wav);
    if !non_empty_file(&tts_dir.join("model.safetensors")) || !non_empty_file(&tts_dir.join("speech_tokenizer/model.safetensors")) {
        push(Check {
            category: Category::Models,
            name: "Voice / TTS",
            status: Status::Fail,
            detail: "missing Qwen3-TTS-12Hz-0.6B-Base weights (~1.8 GB)".into(),
            hint: Some("Tap 'Download Offline Models' below".into()),
        });
    } else if !missing_ref.is_empty() {
        push(Check {
            category: Category::Models,
            name: "Voice / TTS",
            status: Status::Fail,
            detail: format!("missing voice reference: {}", missing_ref.join(", ")),
            hint: Some("Rebuild iOS bundle with assets/voice/ref.wav + ref.txt".into()),
        });
    } else {
        push(Check {
            category: Category::Models,
            name: "Voice / TTS",
            status: Status::Ok,
            detail: "Qwen3-TTS 0.6B voice clone (on-device Metal)".into(),
            hint: None,
        });
    }

    push(check_avatar(avatar));

    let knowledge = crate::env("KNOWLEDGE", "assets/knowledge/fanren.md");
    if knowledge.trim().is_empty() {
        push(Check { category: Category::Models, name: "Knowledge pack", status: Status::Ok, detail: "disabled".into(), hint: None });
    } else if non_empty_file(Path::new(&knowledge)) {
        push(Check { category: Category::Models, name: "Knowledge pack", status: Status::Ok, detail: knowledge, hint: None });
    } else {
        push(Check {
            category: Category::Models,
            name: "Knowledge pack",
            status: Status::Warn,
            detail: format!("missing {knowledge}; continuing without knowledge pack"),
            hint: None,
        });
    }

    // ==================== 3. CONNECTIONS ====================
    let missing_mb = crate::ios_models::missing_approx_mb();
    if missing_mb > 0 {
        match probe_tcp("huggingface.co", 443, PROBE_TIMEOUT) {
            Ok(ms) => push(Check {
                category: Category::Connections,
                name: "Model hub",
                status: Status::Ok,
                detail: format!("huggingface.co reachable ({ms} ms) — ~{missing_mb} MB to download"),
                hint: Some("Tap 'Download Offline Models' below on Wi-Fi (one-time setup)".into()),
            }),
            Err(e) => push(Check {
                category: Category::Connections,
                name: "Model hub",
                status: Status::Warn,
                detail: format!("huggingface.co unreachable ({e})"),
                hint: Some("Connect to Wi-Fi or transfer models/ over USB via Finder File Sharing".into()),
            }),
        }
    } else {
        push(Check {
            category: Category::Connections,
            name: "Offline mode",
            status: Status::Ok,
            detail: "100% standalone on-device (no internet or server required)".into(),
            hint: None,
        });
    }

    Report {
        checks,
        devices: Devices {
            available: vec![dev_name.clone()],
            ov: dev_name.clone(),
            llm: dev_name.clone(),
            asr: dev_name,
            sr: None,
            cache_dir: None,
        },
    }
}

/// Run all startup prerequisite checks, invoking `on_check` as each Hardware, Models & Assets,
/// and Connections check completes so the UI can stream live progress on the Preflight screen.
#[cfg(not(target_os = "ios"))]
pub fn run_streaming(avatar: &str, opts: Options, mut on_check: impl FnMut(&Check)) -> Report {
    let mut checks = Vec::new();
    let mut push = |c: Check| {
        on_check(&c);
        checks.push(c);
    };

    // ==================== 1. HARDWARE ====================
    let ov_devs: anyhow::Result<Vec<String>> = (|| {
        let core = openvino::Core::new()?;
        Ok(core.available_devices()?.into_iter().map(|d| d.to_string()).collect())
    })();
    let mut ov_ok = true;
    let available: Vec<String> = match ov_devs {
        Ok(devs) => devs,
        Err(e) => {
            ov_ok = false;
            push(Check {
                category: Category::Hardware,
                name: "OpenVINO",
                status: Status::Fail,
                detail: format!("failed to initialize OpenVINO: {e}"),
                hint: Some("Check OpenVINO libraries in third_party/ov or lib/, or run ./deploy/fetch.sh".into()),
            });
            Vec::new()
        }
    };

    let (ov_dev, ov_warn) = resolve_device(&crate::env("OV_DEVICE", "AUTO"), &available, &["NPU", "GPU", "CPU"]);
    let (llm_dev, llm_warn) = resolve_device(&crate::env("LLM_DEVICE", "AUTO"), &available, &["GPU", "CPU"]);
    let (asr_dev, asr_warn) = resolve_device(&crate::env("ASR_DEVICE", "CPU"), &available, &["CPU", "GPU"]);
    let sr_model = crate::env("SR_MODEL", "models/esrgan_x4.xml");
    let (sr_dev, sr_warn) = resolve_device(&crate::env("SR_DEVICE", "GPU"), &available, &["GPU", "CPU"]);
    let sr_forced_cpu = std::env::var("SR_DEVICE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("CPU"));

    if ov_ok {
        if available.is_empty() {
            push(Check {
                category: Category::Hardware,
                name: "OpenVINO",
                status: Status::Fail,
                detail: "no OpenVINO inference devices found".into(),
                hint: Some("Verify OpenVINO plugins (plugins.xml) next to libopenvino".into()),
            });
        } else {
            push(Check {
                category: Category::Hardware,
                name: "OpenVINO",
                status: Status::Ok,
                detail: format!("[{}] -> wav2lip={ov_dev}, llm={llm_dev}, asr={asr_dev}", available.join(", ")),
                hint: None,
            });
            let mut fallbacks = Vec::new();
            if let Some(w) = ov_warn {
                fallbacks.push(format!("OV_DEVICE: {w}"));
            }
            if let Some(w) = llm_warn {
                fallbacks.push(format!("LLM_DEVICE: {w}"));
            }
            if let Some(w) = asr_warn {
                fallbacks.push(format!("ASR_DEVICE: {w}"));
            }
            if !fallbacks.is_empty() {
                push(Check {
                    category: Category::Hardware,
                    name: "Device fallback",
                    status: Status::Warn,
                    detail: fallbacks.join("; "),
                    hint: Some("Set OV_DEVICE=AUTO / LLM_DEVICE=AUTO in kiosk.env to auto-select".into()),
                });
            }
        }
    }

    let use_metal = bundle::use_metal();
    if use_metal {
        push(Check {
            category: Category::Hardware,
            name: "Metal GPU",
            status: Status::Ok,
            detail: "Apple Silicon Metal (in-process Candle LLM + TTS)".into(),
            hint: None,
        });
    }

    // System RAM
    match system_ram_bytes() {
        Some(bytes) => {
            let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if bytes < MIN_RAM_BYTES {
                push(Check {
                    category: Category::Hardware,
                    name: "System RAM",
                    status: Status::Warn,
                    detail: format!("{gb:.1} GB (8 GB minimum, 16 GB recommended)"),
                    hint: Some("Close other memory-heavy applications if model loading fails".into()),
                });
            } else {
                push(Check {
                    category: Category::Hardware,
                    name: "System RAM",
                    status: Status::Ok,
                    detail: format!("{gb:.1} GB"),
                    hint: None,
                });
            }
        }
        None => push(Check {
            category: Category::Hardware,
            name: "System RAM",
            status: Status::Warn,
            detail: "unable to detect system memory".into(),
            hint: None,
        }),
    }

    // Audio devices (verify default config too: ALSA exposes a virtual "default" device even with no sound card)
    let host = cpal::default_host();
    match host.default_output_device() {
        Some(dev) => match dev.default_output_config() {
            Ok(cfg) => {
                let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "default output".into());
                push(Check {
                    category: Category::Hardware,
                    name: "Audio output",
                    status: Status::Ok,
                    detail: format!("{name} ({} Hz, {} ch)", cfg.sample_rate(), cfg.channels()),
                    hint: None,
                });
            }
            Err(_) => push(Check {
                category: Category::Hardware,
                name: "Audio output",
                status: Status::Warn,
                detail: "no usable output device; app will run silent".into(),
                hint: Some("Connect speakers or headphones".into()),
            }),
        },
        None => push(Check {
            category: Category::Hardware,
            name: "Audio output",
            status: Status::Warn,
            detail: "no output device found; app will run silent".into(),
            hint: Some("Connect speakers or headphones".into()),
        }),
    }
    match host.default_input_device() {
        Some(dev) => match dev.default_input_config() {
            Ok(cfg) => {
                let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "default input".into());
                push(Check {
                    category: Category::Hardware,
                    name: "Audio input",
                    status: Status::Ok,
                    detail: format!("{name} ({} Hz, {} ch)", cfg.sample_rate(), cfg.channels()),
                    hint: None,
                });
            }
            Err(_) => push(Check {
                category: Category::Hardware,
                name: "Audio input",
                status: Status::Warn,
                detail: "no usable microphone; voice input disabled".into(),
                hint: Some(if cfg!(target_os = "macos") {
                    "Grant access in System Settings > Privacy & Security > Microphone".into()
                } else {
                    "Connect a microphone or type messages instead".into()
                }),
            }),
        },
        None => push(Check {
            category: Category::Hardware,
            name: "Audio input",
            status: Status::Warn,
            detail: "no microphone found; voice input disabled".into(),
            hint: Some(if cfg!(target_os = "macos") {
                "Grant access in System Settings > Privacy & Security > Microphone".into()
            } else {
                "Connect a microphone or type messages instead".into()
            }),
        }),
    }

    // OpenVINO model cache dir
    let cache_dir = match std::env::var("OV_CACHE_DIR") {
        Ok(v) if v.trim().is_empty() => {
            push(Check {
                category: Category::Hardware,
                name: "Model cache",
                status: Status::Ok,
                detail: "disabled (OV_CACHE_DIR is empty)".into(),
                hint: None,
            });
            None
        }
        res => {
            let dir = match res {
                Ok(v) => PathBuf::from(v.trim()),
                Err(_) => {
                    let base = bundle::data_dir();
                    if base == Path::new(".") { PathBuf::from("cache") } else { base.join("cache") }
                }
            };
            if probe_writable_dir(&dir) {
                let s = dir.to_string_lossy().into_owned();
                push(Check { category: Category::Hardware, name: "Model cache", status: Status::Ok, detail: s.clone(), hint: None });
                Some(s)
            } else {
                push(Check {
                    category: Category::Hardware,
                    name: "Model cache",
                    status: Status::Warn,
                    detail: format!("{} is not writable; caching disabled", dir.display()),
                    hint: Some("Set OV_CACHE_DIR to a writable folder".into()),
                });
                None
            }
        }
    };

    // ==================== 2. MODELS & ASSETS ====================
    push(check_w2l(&crate::env("W2L_MODEL", "models/wav2lip_gan.xml")));

    let sr = if sr_model.trim().is_empty() {
        None
    } else if sr_dev == "CPU" && !sr_forced_cpu {
        push(Check {
            category: Category::Models,
            name: "Mouth upscaler",
            status: Status::Warn,
            detail: "disabled on CPU to keep 25 fps".into(),
            hint: Some("Set SR_MODEL= in kiosk.env to silence, or SR_DEVICE=CPU to force".into()),
        });
        None
    } else {
        let sr_p = Path::new(&sr_model);
        if non_empty_file(sr_p) && non_empty_file(&sr_p.with_extension("bin")) {
            if let Some(w) = sr_warn {
                push(Check {
                    category: Category::Models,
                    name: "Mouth upscaler",
                    status: Status::Warn,
                    detail: format!("{sr_model} on {sr_dev} ({w})"),
                    hint: None,
                });
            } else {
                push(Check {
                    category: Category::Models,
                    name: "Mouth upscaler",
                    status: Status::Ok,
                    detail: format!("{sr_model} on {sr_dev}"),
                    hint: None,
                });
            }
            Some((sr_model, sr_dev))
        } else {
            push(Check {
                category: Category::Models,
                name: "Mouth upscaler",
                status: Status::Warn,
                detail: format!("missing {sr_model} (.xml/.bin); running without upscaler"),
                hint: Some("Run ./deploy/fetch.sh or set SR_MODEL= to disable".into()),
            });
            None
        }
    };

    let llm_url = crate::env("LLM_URL", "");
    if !llm_url.trim().is_empty() {
        if llm_url.trim().starts_with("http://") {
            push(Check {
                category: Category::Models,
                name: "LLM model",
                status: Status::Ok,
                detail: format!("external service ({llm_url})"),
                hint: None,
            });
        } else {
            push(Check {
                category: Category::Models,
                name: "LLM model",
                status: Status::Fail,
                detail: "LLM_URL must start with http://".into(),
                hint: Some("Set LLM_URL=http://127.0.0.1:8080/v1/chat/completions".into()),
            });
        }
    } else if use_metal {
        let gguf = crate::env("METAL_LLM_MODEL", "models/Qwen3-1.7B-Q4_K_M.gguf");
        let tok = crate::env("METAL_LLM_TOKENIZER", "models/Qwen3-1.7B-tokenizer.json");
        if non_empty_file(Path::new(&gguf)) && non_empty_file(Path::new(&tok)) {
            push(Check {
                category: Category::Models,
                name: "LLM model",
                status: Status::Ok,
                detail: format!("Rust Metal GPU ({gguf})"),
                hint: None,
            });
        } else {
            push(Check {
                category: Category::Models,
                name: "LLM model",
                status: Status::Fail,
                detail: format!("missing Metal LLM files ({gguf} / {tok})"),
                hint: Some("Run ./deploy/fetch.sh macos".into()),
            });
        }
    } else {
        push(check_llm(&crate::env("LLM_MODEL", "models/Qwen3-1.7B-int4-ov")));
    }

    push(check_asr(&default_asr_model()));
    push(check_vad());

    // Voice / TTS
    let voice_wav = crate::env("VOICE", "assets/voice/ref.wav");
    let tts_url = crate::env("TTS_URL", "");
    if !tts_url.trim().is_empty() {
        let mut errs = Vec::new();
        if !tts_url.trim().starts_with("http://") {
            errs.push("TTS_URL must start with http://".into());
        }
        errs.extend(check_voice_ref(&voice_wav).into_iter().map(|m| format!("missing {m}")));
        if errs.is_empty() {
            push(Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Ok,
                detail: format!("external service ({tts_url})"),
                hint: None,
            });
        } else {
            push(Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Fail,
                detail: errs.join("; "),
                hint: Some("Set TTS_URL=http://127.0.0.1:9880/tts and provide VOICE ref .wav + .txt".into()),
            });
        }
    } else if use_metal {
        let dir = crate::env("METAL_TTS_MODEL", "models/Qwen3-TTS-12Hz-0.6B-Base");
        let missing = check_voice_ref(&voice_wav);
        if !non_empty_file(&Path::new(&dir).join("model.safetensors")) {
            push(Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Fail,
                detail: format!("missing Metal Qwen3-TTS weights in {dir}"),
                hint: Some("Run ./deploy/fetch.sh macos".into()),
            });
        } else if missing.is_empty() {
            push(Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Ok,
                detail: format!("Rust Metal Qwen3-TTS ({dir})"),
                hint: None,
            });
        } else {
            push(Check {
                category: Category::Models,
                name: "Voice / TTS",
                status: Status::Fail,
                detail: format!("missing voice reference: {}", missing.join(", ")),
                hint: Some("Provide VOICE ref .wav and matching .txt transcript".into()),
            });
        }
    } else {
        push(check_tts_model(&crate::default_tts_model(), &voice_wav));
    }

    push(check_avatar(avatar));

    let knowledge = crate::env("KNOWLEDGE", "assets/knowledge/fanren.md");
    if knowledge.trim().is_empty() {
        push(Check { category: Category::Models, name: "Knowledge pack", status: Status::Ok, detail: "disabled".into(), hint: None });
    } else if non_empty_file(Path::new(&knowledge)) {
        push(Check { category: Category::Models, name: "Knowledge pack", status: Status::Ok, detail: knowledge, hint: None });
    } else {
        push(Check {
            category: Category::Models,
            name: "Knowledge pack",
            status: Status::Warn,
            detail: format!("missing {knowledge}; continuing without knowledge pack"),
            hint: Some("Add the file or set KNOWLEDGE= to silence".into()),
        });
    }

    // ==================== 3. CONNECTIONS ====================
    let port_s = crate::env("PORT", "8090");
    let lan_ip = local_lan_ip();
    if port_s.trim() == "0" {
        push(Check {
            category: Category::Connections,
            name: "Web kiosk port",
            status: Status::Ok,
            detail: "disabled (PORT=0)".into(),
            hint: None,
        });
    } else {
        match port_s.trim().parse::<u16>() {
            Ok(port) if opts.web_serving => {
                let addr = lan_ip.map_or_else(|| format!("0.0.0.0:{port}"), |ip| format!("http://{ip}:{port}"));
                push(Check {
                    category: Category::Connections,
                    name: "Web kiosk port",
                    status: Status::Ok,
                    detail: format!("{addr} serving (active)"),
                    hint: None,
                });
            }
            Ok(port) => match TcpListener::bind(("0.0.0.0", port)) {
                Ok(_) => {
                    let addr = lan_ip.map_or_else(|| format!("0.0.0.0:{port}"), |ip| format!("http://{ip}:{port}"));
                    push(Check {
                        category: Category::Connections,
                        name: "Web kiosk port",
                        status: Status::Ok,
                        detail: format!("{addr} available"),
                        hint: None,
                    });
                }
                Err(e) => push(Check {
                    category: Category::Connections,
                    name: "Web kiosk port",
                    status: Status::Warn,
                    detail: format!("port {port} busy ({e})"),
                    hint: Some("Set PORT=<other> or PORT=0 in kiosk.env".into()),
                }),
            },
            Err(_) => push(Check {
                category: Category::Connections,
                name: "Web kiosk port",
                status: Status::Warn,
                detail: format!("invalid PORT value: {port_s}"),
                hint: Some("Set PORT to a number (default 8090) or 0 to disable".into()),
            }),
        }
    }

    let asr_url = crate::env("ASR_URL", "");
    let mut external_count = 0usize;
    if !llm_url.trim().is_empty() {
        external_count += 1;
        push(check_endpoint("LLM endpoint", "LLM_URL", &llm_url, true, false));
    }
    if !asr_url.trim().is_empty() {
        external_count += 1;
        push(check_endpoint("ASR endpoint", "ASR_URL", &asr_url, true, false));
    }
    if !tts_url.trim().is_empty() {
        external_count += 1;
        push(check_endpoint("TTS endpoint", "TTS_URL", &tts_url, true, false));
    }

    let otel_url = crate::env("OTEL_EXPORTER_OTLP_ENDPOINT", "");
    if !otel_url.trim().is_empty() {
        push(check_endpoint("Telemetry (OTLP)", "OTEL_EXPORTER_OTLP_ENDPOINT", &otel_url, false, true));
    }

    drop(push);
    let missing_models = checks.iter().any(|c| c.category == Category::Models && c.status == Status::Fail);
    let net_check = if missing_models {
        match probe_tcp("huggingface.co", 443, PROBE_TIMEOUT) {
            Ok(ms) => Some(Check {
                category: Category::Connections,
                name: "Model hub",
                status: Status::Ok,
                detail: format!("huggingface.co reachable ({ms} ms)"),
                hint: Some("Run ./deploy/fetch.sh to download missing models".into()),
            }),
            Err(e) => Some(Check {
                category: Category::Connections,
                name: "Model hub",
                status: Status::Warn,
                detail: format!("huggingface.co unreachable ({e})"),
                hint: Some("Check internet/proxy or copy models/ from another machine".into()),
            }),
        }
    } else if external_count == 0 {
        Some(Check {
            category: Category::Connections,
            name: "Offline mode",
            status: Status::Ok,
            detail: "100% local in-process (no internet required)".into(),
            hint: None,
        })
    } else {
        None
    };
    if let Some(c) = net_check {
        on_check(&c);
        checks.push(c);
    }

    Report { checks, devices: Devices { available, ov: ov_dev, llm: llm_dev, asr: asr_dev, sr, cache_dir } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn tmp_dir(label: &str) -> PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!("yinyue-prereq-{label}-{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn resolve_device_auto_exact_prefix_and_fallback() {
        let all: Vec<String> = ["CPU", "GPU.0", "GPU.1", "NPU"].into_iter().map(String::from).collect();
        assert_eq!(resolve_device("AUTO", &all, &["NPU", "GPU", "CPU"]), ("NPU".into(), None));
        assert_eq!(resolve_device("", &all, &["GPU", "CPU"]), ("GPU.0".into(), None));
        assert_eq!(resolve_device("auto", &all, &["CPU", "GPU"]), ("CPU".into(), None));
        assert_eq!(resolve_device("GPU", &all, &["GPU", "CPU"]), ("GPU.0".into(), None));
        assert_eq!(resolve_device("gpu.1", &all, &["GPU", "CPU"]), ("GPU.1".into(), None));
        assert_eq!(resolve_device("CPU", &all, &["NPU", "GPU", "CPU"]), ("CPU".into(), None));

        let cpu_only = vec!["CPU".to_string()];
        let (dev, warn) = resolve_device("NPU", &cpu_only, &["NPU", "GPU", "CPU"]);
        assert_eq!(dev, "CPU");
        assert!(warn.as_deref().is_some_and(|w| w.contains("NPU") && w.contains("CPU")));

        let (dev, warn) = resolve_device("GPU.1", &["CPU".into(), "GPU.0".into()], &["GPU", "CPU"]);
        assert_eq!(dev, "GPU.0");
        assert!(warn.is_some());

        assert_eq!(resolve_device("AUTO", &[], &["GPU", "CPU"]), ("CPU".into(), None));
        let (dev, warn) = resolve_device("GPU", &[], &["GPU", "CPU"]);
        assert_eq!(dev, "CPU");
        assert!(warn.is_some());
    }

    #[test]
    fn report_ok_warnings_and_category_counts() {
        let r = Report {
            checks: vec![
                Check { category: Category::Hardware, name: "hw1", status: Status::Ok, detail: String::new(), hint: None },
                Check { category: Category::Hardware, name: "hw2", status: Status::Warn, detail: String::new(), hint: None },
                Check { category: Category::Models, name: "m1", status: Status::Ok, detail: String::new(), hint: None },
                Check { category: Category::Connections, name: "c1", status: Status::Fail, detail: String::new(), hint: None },
            ],
            devices: Devices { available: vec!["CPU".into()], ov: "CPU".into(), llm: "CPU".into(), asr: "CPU".into(), sr: None, cache_dir: None },
        };
        assert!(!r.ok());
        assert_eq!(r.warnings(), 1);
        assert_eq!(r.failures(), 1);
        assert_eq!(category_counts(&r.checks, Category::Hardware), (1, 1, 0));
        assert_eq!(category_counts(&r.checks, Category::Models), (1, 0, 0));
        assert_eq!(category_counts(&r.checks, Category::Connections), (0, 0, 1));
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn endpoint_parsing_and_tcp_probe() {
        assert_eq!(parse_endpoint("http://127.0.0.1:8080/v1/chat", false).unwrap(), ("127.0.0.1".into(), 8080));
        assert_eq!(parse_endpoint("http://localhost/asr", false).unwrap(), ("localhost".into(), 80));
        assert_eq!(parse_endpoint("https://collector.local:4318/v1/traces", true).unwrap(), ("collector.local".into(), 4318));
        assert_eq!(parse_endpoint("http://[::1]:9880/tts", false).unwrap(), ("::1".into(), 9880));
        assert!(parse_endpoint("https://example.com", false).is_err());
        assert!(parse_endpoint("ftp://host:21", true).is_err());

        // Live TCP listener should pass connectivity probe; reserved closed port (port 1, outside
        // ephemeral range so Linux loopback TCP simultaneous-open cannot self-connect) should fail/warn.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let ok = check_endpoint("LLM endpoint", "LLM_URL", &format!("http://127.0.0.1:{port}/v1/chat"), true, false);
        assert_eq!(ok.category, Category::Connections);
        assert_eq!(ok.status, Status::Ok);
        assert!(ok.detail.contains("reachable"));
        drop(listener);

        let fail = check_endpoint("LLM endpoint", "LLM_URL", "http://127.0.0.1:1/v1/chat", true, false);
        assert_eq!(fail.status, Status::Fail);
        let warn = check_endpoint("Telemetry (OTLP)", "OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1", false, true);
        assert_eq!(warn.status, Status::Warn);
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn missing_model_and_avatar_detection() {
        let d = tmp_dir("missing");
        assert_eq!(check_w2l(&d.join("wav2lip.xml").to_string_lossy()).status, Status::Fail);
        std::fs::write(d.join("wav2lip.xml"), b"<net/>").unwrap();
        assert_eq!(check_w2l(&d.join("wav2lip.xml").to_string_lossy()).status, Status::Fail); // .bin still missing
        std::fs::write(d.join("wav2lip.bin"), b"weights").unwrap();
        assert_eq!(check_w2l(&d.join("wav2lip.xml").to_string_lossy()).status, Status::Ok);

        assert_eq!(check_llm(&d.to_string_lossy()).status, Status::Fail);
        std::fs::write(d.join("openvino_language_model.xml"), b"<vlm/>").unwrap();
        assert_eq!(check_llm(&d.to_string_lossy()).status, Status::Ok);

        assert_eq!(check_asr(&d.to_string_lossy()).status, Status::Fail);
        std::fs::write(d.join("openvino_encoder_model.xml"), b"<asr/>").unwrap();
        assert_eq!(check_asr(&d.to_string_lossy()).status, Status::Ok);

        // Avatar JSON: missing file, broken JSON, missing first frame, valid clip, valid still
        assert_eq!(check_avatar(&d.join("nope.json").to_string_lossy()).status, Status::Fail);
        let bad = d.join("bad.json");
        std::fs::write(&bad, "{not json").unwrap();
        assert_eq!(check_avatar(&bad.to_string_lossy()).status, Status::Fail);

        let clip = d.join("clip.json");
        std::fs::write(&clip, r#"{"frames":"f/%04d.jpg","count":1,"boxes":[[0,0,10,10]]}"#).unwrap();
        assert_eq!(check_avatar(&clip.to_string_lossy()).status, Status::Fail);
        std::fs::create_dir_all(d.join("f")).unwrap();
        std::fs::write(d.join("f/0001.jpg"), b"jpg").unwrap();
        assert_eq!(check_avatar(&clip.to_string_lossy()).status, Status::Ok);

        let still = d.join("still.json");
        std::fs::write(&still, r#"{"image":"a.png","box":[0,0,10,10]}"#).unwrap();
        assert_eq!(check_avatar(&still.to_string_lossy()).status, Status::Fail);
        std::fs::write(d.join("a.png"), b"png").unwrap();
        assert_eq!(check_avatar(&still.to_string_lossy()).status, Status::Ok);

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn meminfo_parsing() {
        let sample = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\n";
        assert_eq!(parse_meminfo_bytes(sample), Some(16_384_000 * 1024));
        assert_eq!(parse_meminfo_bytes("MemFree: 100 kB\n"), None);
    }
}
