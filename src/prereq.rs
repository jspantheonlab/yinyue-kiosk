//! Startup prerequisite and environment diagnostics: OpenVINO runtime & smart device selection,
//! writable model cache, required models/assets/voice files, audio devices, web port, and system RAM.
use crate::bundle::{self, GsvPaths};
use cpal::traits::{DeviceTrait, HostTrait};
use std::net::TcpListener;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Ok,
    Warn,
    Fail,
}

#[derive(Clone, Debug)]
pub struct Check {
    pub name: &'static str,
    pub status: Status,
    pub detail: String,
    pub hint: Option<String>,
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

    pub fn print(&self) {
        crate::log!("=== 銀月 (Yinyue) prerequisite check ===");
        for c in &self.checks {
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
        let fails = self.checks.iter().filter(|c| c.status == Status::Fail).count();
        let warns = self.warnings();
        let oks = self.checks.len() - warns - fails;
        crate::log!("=== summary: {oks} ok, {warns} warn, {fails} fail ===");
    }
}

const GSV_REQUIRED_FILES: &[&str] = &[
    "pretrained_models/chinese-hubert-base/pytorch_model.bin",
    "pretrained_models/chinese-roberta-wwm-ext-large/pytorch_model.bin",
    "pretrained_models/s1v3.ckpt",
    "pretrained_models/v2Pro/s2Gv2Pro.pth",
    "pretrained_models/sv/pretrained_eres2netv2w24s4ep4.ckpt",
    "pretrained_models/fast_langdetect/lid.176.bin",
    "text/G2PWModel/g2pW.onnx",
];

const MIN_RAM_BYTES: u64 = 8 * 1024 * 1024 * 1024;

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
        Check { name: "Wav2Lip model", status: Status::Ok, detail: xml_path.into(), hint: None }
    } else {
        Check {
            name: "Wav2Lip model",
            status: Status::Fail,
            detail: format!("missing {}", missing.join(", ")),
            hint: Some("Run deploy/fetch.sh or set W2L_MODEL".into()),
        }
    }
}

fn check_llm(dir_path: &str) -> Check {
    let dir = Path::new(dir_path);
    if dir.is_dir() && (non_empty_file(&dir.join("openvino_model.xml")) || non_empty_file(&dir.join("openvino_language_model.xml"))) {
        Check { name: "LLM model", status: Status::Ok, detail: dir_path.into(), hint: None }
    } else {
        Check {
            name: "LLM model",
            status: Status::Fail,
            detail: format!("missing openvino_model.xml (or openvino_language_model.xml) in {dir_path}"),
            hint: Some("Run deploy/fetch.sh or set LLM_MODEL".into()),
        }
    }
}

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

fn check_asr(dir_path: &str) -> Check {
    let asr_url = crate::env("ASR_URL", "");
    if !asr_url.trim().is_empty() {
        return if asr_url.starts_with("http://") {
            Check { name: "ASR model", status: Status::Ok, detail: format!("external {asr_url}"), hint: None }
        } else {
            Check {
                name: "ASR model",
                status: Status::Fail,
                detail: "ASR_URL must start with http://".into(),
                hint: Some("Set ASR_URL=http://127.0.0.1:9890/asr".into()),
            }
        };
    }
    if crate::asr::SenseVoice::is_model_dir(dir_path) {
        return Check { name: "ASR model", status: Status::Ok, detail: format!("SenseVoiceSmall INT8 ({dir_path})"), hint: None };
    }
    let dir = Path::new(dir_path);
    if dir.is_dir() && non_empty_file(&dir.join("openvino_encoder_model.xml")) {
        Check { name: "ASR model", status: Status::Ok, detail: format!("Whisper ({dir_path})"), hint: None }
    } else {
        Check {
            name: "ASR model",
            status: Status::Fail,
            detail: format!("missing SenseVoice or Whisper model in {dir_path}"),
            hint: Some("Run deploy/fetch.sh or set ASR_MODEL / ASR_URL".into()),
        }
    }
}

fn check_vad() -> Check {
    let path = crate::env("VAD_MODEL", "models/silero_vad.xml");
    if path.trim().is_empty() {
        Check { name: "Voice activity (VAD)", status: Status::Ok, detail: "energy RMS (VAD_MODEL disabled)".into(), hint: None }
    } else if non_empty_file(Path::new(&path)) {
        Check { name: "Voice activity (VAD)", status: Status::Ok, detail: format!("Silero VAD v5 ({path})"), hint: None }
    } else {
        Check {
            name: "Voice activity (VAD)",
            status: Status::Warn,
            detail: format!("missing {path}; using energy RMS fallback"),
            hint: Some("Run python3 tools/convert_silero_vad.py for neural VAD".into()),
        }
    }
}

fn check_avatar(json_path: &str) -> Check {
    let fail = |detail: String| Check {
        name: "Avatar",
        status: Status::Fail,
        detail,
        hint: Some("Set AVATAR to a valid avatar JSON (e.g. assets/fox7.json)".into()),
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
        Check { name: "Avatar", status: Status::Ok, detail: format!("{json_path} ({count} frames)"), hint: None }
    } else if let Some(img) = meta["image"].as_str() {
        let valid_box = meta["box"].as_array().is_some_and(|b| b.len() == 4);
        if !valid_box {
            return fail(format!("{json_path}: missing 4-element face box"));
        }
        let p = dir.join(img);
        if !non_empty_file(&p) {
            return fail(format!("missing avatar image {}", p.display()));
        }
        Check { name: "Avatar", status: Status::Ok, detail: format!("{json_path} (still image)"), hint: None }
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

fn check_gsv(gsv: &GsvPaths, voice_wav: &str) -> Check {
    let mut missing = Vec::new();
    if !gsv.python.is_file() {
        missing.push(gsv.python.display().to_string());
    }
    let api = gsv.dir.join("api_v2.py");
    if !non_empty_file(&api) {
        missing.push(api.display().to_string());
    }
    if !non_empty_file(&gsv.config) {
        missing.push(gsv.config.display().to_string());
    }
    let base = gsv.dir.join("GPT_SoVITS");
    for rel in GSV_REQUIRED_FILES {
        if !non_empty_file(&base.join(rel)) {
            missing.push(format!("GPT_SoVITS/{rel}"));
        }
    }
    missing.extend(check_voice_ref(voice_wav));
    if missing.is_empty() {
        Check { name: "Voice / TTS", status: Status::Ok, detail: format!("GPT-SoVITS ({})", gsv.dir.display()), hint: None }
    } else {
        Check {
            name: "Voice / TTS",
            status: Status::Fail,
            detail: format!("incomplete GPT-SoVITS setup, missing: {}", missing.join(", ")),
            hint: Some("Run deploy/fetch.sh to download GPT-SoVITS weights and reference voice".into()),
        }
    }
}

fn check_tts_model(dir_path: &str, voice_wav: &str) -> Check {
    let dir = Path::new(dir_path);
    let has_xml = dir.is_dir()
        && std::fs::read_dir(dir)
            .ok()
            .is_some_and(|rd| rd.flatten().any(|e| e.path().extension().is_some_and(|x| x == "xml") && non_empty_file(&e.path())));
    if !has_xml {
        return Check {
            name: "Voice / TTS",
            status: Status::Fail,
            detail: format!("no bundled gsv/, no TTS_URL, and no OpenVINO TTS model in {dir_path}"),
            hint: Some("Run deploy/fetch.sh, set TTS_URL, or set TTS_MODEL".into()),
        };
    }
    if dir.join("openvino_talker_model.xml").is_file() {
        let missing = check_voice_ref(voice_wav);
        if !missing.is_empty() {
            return Check {
                name: "Voice / TTS",
                status: Status::Fail,
                detail: format!("missing voice reference: {}", missing.join(", ")),
                hint: Some("Provide VOICE ref .wav and matching .txt transcript".into()),
            };
        }
    }
    Check { name: "Voice / TTS", status: Status::Ok, detail: format!("OpenVINO TTS ({dir_path})"), hint: None }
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

#[cfg(not(any(target_os = "macos", target_os = "linux", windows)))]
fn system_ram_bytes() -> Option<u64> {
    None
}

/// Run all startup prerequisite checks for `avatar` and compute the resolved OpenVINO device plan.
pub fn run(avatar: &str) -> Report {
    let mut checks = Vec::new();

    // 1. OpenVINO runtime & available devices
    let ov_devs: anyhow::Result<Vec<String>> = (|| {
        let core = openvino::Core::new()?;
        Ok(core.available_devices()?.into_iter().map(|d| d.to_string()).collect())
    })();
    let available: Vec<String> = match ov_devs {
        Ok(devs) => devs,
        Err(e) => {
            checks.push(Check {
                name: "OpenVINO runtime",
                status: Status::Fail,
                detail: format!("failed to initialize OpenVINO: {e}"),
                hint: Some("Check OpenVINO libraries in third_party/ov or lib/, or run deploy/fetch.sh".into()),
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

    if checks.is_empty() {
        if available.is_empty() {
            checks.push(Check {
                name: "OpenVINO runtime",
                status: Status::Fail,
                detail: "no OpenVINO inference devices found".into(),
                hint: Some("Verify OpenVINO plugins (plugins.xml) next to libopenvino".into()),
            });
        } else {
            checks.push(Check {
                name: "OpenVINO runtime",
                status: Status::Ok,
                detail: format!("devices [{}] -> wav2lip={ov_dev}, llm={llm_dev}, asr={asr_dev}", available.join(", ")),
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
                checks.push(Check {
                    name: "Device fallback",
                    status: Status::Warn,
                    detail: fallbacks.join("; "),
                    hint: Some("Set OV_DEVICE=AUTO / LLM_DEVICE=AUTO in kiosk.env to auto-select".into()),
                });
            }
        }
    }

    let sr = if sr_model.trim().is_empty() {
        None
    } else if sr_dev == "CPU" && !sr_forced_cpu {
        checks.push(Check {
            name: "Mouth upscaler",
            status: Status::Warn,
            detail: "Mouth upscaler off on CPU to keep 25 fps".into(),
            hint: Some("Set SR_MODEL= in kiosk.env to silence, or SR_DEVICE=CPU to force".into()),
        });
        None
    } else {
        let sr_p = Path::new(&sr_model);
        if non_empty_file(sr_p) && non_empty_file(&sr_p.with_extension("bin")) {
            if let Some(w) = sr_warn {
                checks.push(Check {
                    name: "Mouth upscaler",
                    status: Status::Warn,
                    detail: format!("{sr_model} on {sr_dev} ({w})"),
                    hint: None,
                });
            } else {
                checks.push(Check {
                    name: "Mouth upscaler",
                    status: Status::Ok,
                    detail: format!("{sr_model} on {sr_dev}"),
                    hint: None,
                });
            }
            Some((sr_model, sr_dev))
        } else {
            checks.push(Check {
                name: "Mouth upscaler",
                status: Status::Warn,
                detail: format!("missing {sr_model} (.xml/.bin); running without upscaler"),
                hint: Some("Run deploy/fetch.sh or set SR_MODEL= to disable".into()),
            });
            None
        }
    };

    // 2. OpenVINO model cache dir
    let cache_dir = match std::env::var("OV_CACHE_DIR") {
        Ok(v) if v.trim().is_empty() => {
            checks.push(Check { name: "Model cache", status: Status::Ok, detail: "disabled (OV_CACHE_DIR is empty)".into(), hint: None });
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
                checks.push(Check { name: "Model cache", status: Status::Ok, detail: s.clone(), hint: None });
                Some(s)
            } else {
                checks.push(Check {
                    name: "Model cache",
                    status: Status::Warn,
                    detail: format!("{} is not writable; caching disabled", dir.display()),
                    hint: Some("Set OV_CACHE_DIR to a writable folder".into()),
                });
                None
            }
        }
    };

    // 3. Required models & assets
    let use_mlx = bundle::use_mlx();
    let llm_url = crate::env("LLM_URL", "");
    checks.push(check_w2l(&crate::env("W2L_MODEL", "models/wav2lip_gan.xml")));
    if !llm_url.trim().is_empty() {
        if llm_url.starts_with("http://") {
            checks.push(Check { name: "LLM model", status: Status::Ok, detail: format!("external {llm_url}"), hint: None });
        } else {
            checks.push(Check {
                name: "LLM model",
                status: Status::Fail,
                detail: "LLM_URL must start with http://".into(),
                hint: Some("Set LLM_URL=http://127.0.0.1:9890/v1/chat/completions".into()),
            });
        }
    } else if use_mlx {
        checks.push(Check { name: "LLM model", status: Status::Ok, detail: "Apple Silicon MLX Metal GPU".into(), hint: None });
    } else {
        checks.push(check_llm(&crate::env("LLM_MODEL", "models/Qwen3-1.7B-int4-ov")));
    }
    checks.push(check_asr(&default_asr_model()));
    checks.push(check_vad());
    checks.push(check_avatar(avatar));
    let knowledge = crate::env("KNOWLEDGE", "assets/knowledge/fanren.md");
    if knowledge.trim().is_empty() {
        checks.push(Check { name: "Knowledge pack", status: Status::Ok, detail: "disabled".into(), hint: None });
    } else if non_empty_file(Path::new(&knowledge)) {
        checks.push(Check { name: "Knowledge pack", status: Status::Ok, detail: knowledge, hint: None });
    } else {
        checks.push(Check {
            name: "Knowledge pack",
            status: Status::Warn,
            detail: format!("missing {knowledge}; continuing without knowledge pack"),
            hint: Some("Add the file or set KNOWLEDGE= to silence".into()),
        });
    }

    // 4. Voice / TTS
    let voice_wav = crate::env("VOICE", "assets/voice/ref.wav");
    let tts_url = crate::env("TTS_URL", "");
    if !tts_url.trim().is_empty() {
        let mut errs = Vec::new();
        if !tts_url.starts_with("http://") {
            errs.push("TTS_URL must start with http://".into());
        }
        errs.extend(check_voice_ref(&voice_wav).into_iter().map(|m| format!("missing {m}")));
        if errs.is_empty() {
            checks.push(Check { name: "Voice / TTS", status: Status::Ok, detail: format!("external {tts_url}"), hint: None });
        } else {
            checks.push(Check {
                name: "Voice / TTS",
                status: Status::Fail,
                detail: errs.join("; "),
                hint: Some("Set TTS_URL=http://127.0.0.1:9880/tts and provide VOICE ref .wav + .txt".into()),
            });
        }
    } else if use_mlx {
        let missing = check_voice_ref(&voice_wav);
        if missing.is_empty() {
            checks.push(Check { name: "Voice / TTS", status: Status::Ok, detail: "Apple Silicon MLX Qwen3-TTS (Metal GPU)".into(), hint: None });
        } else {
            checks.push(Check {
                name: "Voice / TTS",
                status: Status::Fail,
                detail: format!("missing voice reference: {}", missing.join(", ")),
                hint: Some("Provide VOICE ref .wav and matching .txt transcript".into()),
            });
        }
    } else if let Some(gsv) = bundle::find_gsv() {
        checks.push(check_gsv(&gsv, &voice_wav));
    } else {
        checks.push(check_tts_model(&crate::env("TTS_MODEL", "models/Kokoro-82M-int8-ov"), &voice_wav));
    }

    // 5. Audio devices
    let host = cpal::default_host();
    match host.default_output_device() {
        Some(dev) => {
            let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "default output".into());
            checks.push(Check { name: "Audio output", status: Status::Ok, detail: name, hint: None });
        }
        None => checks.push(Check {
            name: "Audio output",
            status: Status::Warn,
            detail: "no output device found; app will run silent".into(),
            hint: Some("Connect speakers or headphones".into()),
        }),
    }
    match host.default_input_device() {
        Some(dev) => {
            let name = dev.description().map(|d| d.name().to_string()).unwrap_or_else(|_| "default input".into());
            checks.push(Check { name: "Audio input", status: Status::Ok, detail: name, hint: None });
        }
        None => checks.push(Check {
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

    // 6. Web port
    let port_s = crate::env("PORT", "8090");
    if port_s.trim() == "0" {
        checks.push(Check { name: "Web port", status: Status::Ok, detail: "disabled (PORT=0)".into(), hint: None });
    } else {
        match port_s.trim().parse::<u16>() {
            Ok(port) => match TcpListener::bind(("0.0.0.0", port)) {
                Ok(_) => checks.push(Check { name: "Web port", status: Status::Ok, detail: format!("0.0.0.0:{port} available"), hint: None }),
                Err(e) => checks.push(Check {
                    name: "Web port",
                    status: Status::Warn,
                    detail: format!("port {port} busy ({e})"),
                    hint: Some("Set PORT=<other> or PORT=0 in kiosk.env".into()),
                }),
            },
            Err(_) => checks.push(Check {
                name: "Web port",
                status: Status::Warn,
                detail: format!("invalid PORT value: {port_s}"),
                hint: Some("Set PORT to a number (default 8090) or 0 to disable".into()),
            }),
        }
    }

    // 7. System RAM
    match system_ram_bytes() {
        Some(bytes) => {
            let gb = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            if bytes < MIN_RAM_BYTES {
                checks.push(Check {
                    name: "System RAM",
                    status: Status::Warn,
                    detail: format!("{gb:.1} GB (8 GB minimum, 16 GB recommended)"),
                    hint: Some("Close other memory-heavy applications if model loading fails".into()),
                });
            } else {
                checks.push(Check { name: "System RAM", status: Status::Ok, detail: format!("{gb:.1} GB"), hint: None });
            }
        }
        None => checks.push(Check {
            name: "System RAM",
            status: Status::Warn,
            detail: "unable to detect system memory".into(),
            hint: None,
        }),
    }

    Report { checks, devices: Devices { available, ov: ov_dev, llm: llm_dev, asr: asr_dev, sr, cache_dir } }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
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
    fn report_ok_and_warnings() {
        let mk = |statuses: &[Status]| Report {
            checks: statuses.iter().map(|&status| Check { name: "x", status, detail: String::new(), hint: None }).collect(),
            devices: Devices { available: vec!["CPU".into()], ov: "CPU".into(), llm: "CPU".into(), asr: "CPU".into(), sr: None, cache_dir: None },
        };
        let r_ok = mk(&[Status::Ok, Status::Warn, Status::Warn]);
        assert!(r_ok.ok());
        assert_eq!(r_ok.warnings(), 2);

        let r_fail = mk(&[Status::Ok, Status::Warn, Status::Fail]);
        assert!(!r_fail.ok());
        assert_eq!(r_fail.warnings(), 1);
    }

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
    fn gsv_file_check_catches_missing_weights() {
        let d = tmp_dir("gsv");
        let py = d.join("python3");
        let cfg = d.join("tts.yaml");
        let wav = d.join("ref.wav");
        let txt = d.join("ref.txt");
        let gsv = GsvPaths { dir: d.join("GPT-SoVITS"), python: py.clone(), config: cfg.clone() };
        std::fs::create_dir_all(gsv.dir.join("GPT_SoVITS")).unwrap();
        std::fs::write(&py, b"py").unwrap();
        std::fs::write(&cfg, b"custom:").unwrap();
        std::fs::write(gsv.dir.join("api_v2.py"), b"# api").unwrap();
        std::fs::write(&wav, b"RIFF").unwrap();
        std::fs::write(&txt, b"hello").unwrap();

        // Missing all 7 pretrained files -> Fail
        let c = check_gsv(&gsv, &wav.to_string_lossy());
        assert_eq!(c.status, Status::Fail);
        assert!(c.detail.contains("s1v3.ckpt"));

        // Populate all 7 -> Ok
        for rel in GSV_REQUIRED_FILES {
            let p = gsv.dir.join("GPT_SoVITS").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"data").unwrap();
        }
        assert_eq!(check_gsv(&gsv, &wav.to_string_lossy()).status, Status::Ok);

        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn p_core_count_and_cpu_list_parsing() {
        assert_eq!(bundle::parse_cpu_list("0-7"), Some(8));
        assert_eq!(bundle::parse_cpu_list("0,2,4,6"), Some(4));
        assert_eq!(bundle::parse_cpu_list("0-3, 8-11"), Some(8));
        assert_eq!(bundle::parse_cpu_list(""), None);
        assert_eq!(bundle::parse_cpu_list("7-2"), None);
        assert_eq!(bundle::parse_cpu_list("nope"), None);
        #[cfg(target_os = "macos")]
        assert!(bundle::p_core_count().is_some_and(|n| n >= 1));
    }

    #[test]
    fn meminfo_parsing() {
        let sample = "MemTotal:       16384000 kB\nMemFree:         1000000 kB\n";
        assert_eq!(parse_meminfo_bytes(sample), Some(16_384_000 * 1024));
        assert_eq!(parse_meminfo_bytes("MemFree: 100 kB\n"), None);
    }

    #[test]
    fn gsv_port_probing_and_ephemeral_port() {
        let free = bundle::pick_free_port().unwrap();
        assert!(free > 0);
        assert_eq!(bundle::probe_gsv_port(free), bundle::PortState::Free);

        let serve_once = |body: &'static str| -> (u16, std::thread::JoinHandle<()>) {
            let l = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let port = l.local_addr().unwrap().port();
            let h = std::thread::spawn(move || {
                if let Ok((mut s, _)) = l.accept() {
                    let mut req = [0u8; 512];
                    let _ = s.read(&mut req);
                    let resp = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                    let _ = s.write_all(resp.as_bytes());
                }
            });
            (port, h)
        };

        let (gsv_port, h1) = serve_once(r#"{"openapi":"3.1.0","paths":{"/tts":{}}}"#);
        assert_eq!(bundle::probe_gsv_port(gsv_port), bundle::PortState::Gsv);
        h1.join().unwrap();

        let (other_port, h2) = serve_once(r#"{"status":"unrelated"}"#);
        assert_eq!(bundle::probe_gsv_port(other_port), bundle::PortState::Busy);
        h2.join().unwrap();
    }
}
