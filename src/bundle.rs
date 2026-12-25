//! Desktop-app startup: locate bundle resources (flat folder or macOS `.app`), apply `kiosk.env`,
//! resolve a writable data dir for logs/cache, and manage the bundled GPT-SoVITS voice service.
use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct GsvPaths {
    pub dir: PathBuf,
    pub python: PathBuf,
    pub config: PathBuf,
}

#[derive(Clone, Debug)]
pub struct MlxPaths {
    pub python: PathBuf,
    pub script: PathBuf,
}

static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static IN_APP_BUNDLE: AtomicBool = AtomicBool::new(false);

/// Resolve the bundle root (`exe_dir` or macOS `../Resources` when `models/` lives there), `cd` into it,
/// apply `kiosk.env` defaults (only for unset vars), initialize file logging, and return the working dir.
/// Call first at startup while the process is still single-threaded.
pub fn enter() -> Result<PathBuf> {
    let root = if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        if exe_dir.join("models").is_dir() {
            std::env::set_current_dir(&exe_dir)?;
            exe_dir
        } else if let Some(res) = exe_dir.parent().map(|p| p.join("Resources")).filter(|r| r.join("models").is_dir()) {
            // macOS .app Contents/Resources is sealed by codesign: keep writable logs/cache out of the bundle.
            IN_APP_BUNDLE.store(true, Ordering::Relaxed);
            std::env::set_current_dir(&res)?;
            res
        } else {
            std::env::current_dir()?
        }
    } else {
        std::env::current_dir()?
    };
    if let Ok(text) = std::fs::read_to_string("kiosk.env") {
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some((k, v)) = line.split_once('=') {
                let k = k.trim();
                if !k.is_empty() && std::env::var_os(k).is_none() {
                    // SAFETY: called at the top of main, before any other thread exists.
                    unsafe { std::env::set_var(k, v.trim()) };
                }
            }
        }
    }
    crate::telemetry::set_log_file(data_dir().join("logs/app.log"));
    Ok(root)
}

/// True if `path` ends with `*.app/Contents/Resources` (a sealed macOS application bundle).
pub(crate) fn is_macos_app_resources(path: &Path) -> bool {
    let mut comps = path.components().rev();
    let Some(Component::Normal(res)) = comps.next() else { return false };
    let Some(Component::Normal(contents)) = comps.next() else { return false };
    let Some(Component::Normal(app)) = comps.next() else { return false };
    res == "Resources" && contents == "Contents" && app.to_str().is_some_and(|s| s.ends_with(".app"))
}

fn probe_writable(dir: &Path) -> bool {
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

fn platform_data_dir() -> PathBuf {
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join("Library/Application Support/Yinyue");
    }
    #[cfg(windows)]
    if let Some(dir) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("Yinyue");
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        if let Some(xdg) = std::env::var_os("XDG_STATE_HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(xdg).join("yinyue");
        }
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(".local/share/yinyue");
        }
    }
    std::env::temp_dir().join("yinyue")
}

/// Writable directory for `logs/` and `cache/`. Prefers `.` for dev checkouts and flat portable bundles;
/// uses the platform user app-data directory for sealed macOS `.app` bundles or when `.` is read-only.
pub fn data_dir() -> PathBuf {
    DATA_DIR
        .get_or_init(|| {
            let sealed_bundle = IN_APP_BUNDLE.load(Ordering::Relaxed)
                || std::env::current_dir().is_ok_and(|d| is_macos_app_resources(&d));
            if !sealed_bundle && probe_writable(Path::new("./logs")) {
                PathBuf::from(".")
            } else {
                let dir = platform_data_dir();
                let _ = std::fs::create_dir_all(dir.join("logs"));
                dir
            }
        })
        .clone()
}

/// Locate a local GPT-SoVITS installation: packaged (`gsv/`) first, then dev (`third_party/`).
pub fn find_gsv() -> Option<GsvPaths> {
    let pick_py = |candidates: &[&str]| candidates.iter().map(PathBuf::from).find(|p| p.is_file());
    let pkg_dir = PathBuf::from("gsv/GPT-SoVITS");
    if pkg_dir.is_dir() {
        let py = if cfg!(windows) {
            pick_py(&["gsv/python/python.exe"])
        } else {
            pick_py(&["gsv/python/bin/python3", "gsv/python/bin/python"])
        };
        if let Some(python) = py {
            return Some(GsvPaths { dir: pkg_dir, python, config: PathBuf::from("gsv/tts.yaml") });
        }
    }
    let dev_dir = PathBuf::from("third_party/GPT-SoVITS");
    if dev_dir.is_dir() {
        let py = if cfg!(windows) {
            pick_py(&["third_party/gsv-venv/Scripts/python.exe", "third_party/gsv-venv/python.exe"])
        } else {
            pick_py(&["third_party/gsv-venv/bin/python", "third_party/gsv-venv/bin/python3"])
        };
        if let Some(python) = py {
            return Some(GsvPaths { dir: dev_dir, python, config: PathBuf::from("deploy/gsv_tts.yaml") });
        }
    }
    None
}

/// Locate a local Apple Silicon MLX accelerator installation: packaged (`mlx/`) first, then dev (`third_party/`).
pub fn find_mlx() -> Option<MlxPaths> {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return None;
    }
    let pick_py = |candidates: &[&str]| candidates.iter().map(PathBuf::from).find(|p| p.is_file());
    let pkg_script = PathBuf::from("mlx/mlx_serve.py");
    if pkg_script.is_file() {
        if let Some(python) = pick_py(&["mlx/python/bin/python3", "mlx/python/bin/python"]) {
            return Some(MlxPaths { python, script: pkg_script });
        }
    }
    let dev_script = PathBuf::from("tools/mlx_serve.py");
    if dev_script.is_file() {
        if let Some(python) = pick_py(&["third_party/mlx-venv/bin/python", "third_party/mlx-venv/bin/python3"]) {
            return Some(MlxPaths { python, script: dev_script });
        }
    }
    None
}

/// True when the local Apple Silicon MLX Metal GPU server should handle LLM + TTS instead of OpenVINO CPU + GPT-SoVITS.
/// Controlled by `BACKEND=auto|mlx|openvino` (default `auto`: enables MLX on Apple Silicon when installed and no external
/// `LLM_URL`/`TTS_URL` overrides are set).
pub fn use_mlx() -> bool {
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return false;
    }
    let backend = crate::env("BACKEND", "auto");
    if backend.eq_ignore_ascii_case("openvino") {
        return false;
    }
    let ext_llm = std::env::var("LLM_URL").is_ok_and(|u| !u.trim().is_empty());
    let ext_tts = std::env::var("TTS_URL").is_ok_and(|u| !u.trim().is_empty());
    if backend.eq_ignore_ascii_case("mlx") {
        return find_mlx().is_some();
    }
    !ext_llm && !ext_tts && find_mlx().is_some()
}

/// Parse a Linux CPU list like `"0-7"` or `"0,2,4,6"` into its core count.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_cpu_list(spec: &str) -> Option<usize> {
    let mut total = 0usize;
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.trim().parse().ok()?;
            let b: usize = b.trim().parse().ok()?;
            if a > b {
                return None;
            }
            total = total.checked_add(b - a + 1)?;
        } else {
            let _: usize = part.parse().ok()?;
            total = total.checked_add(1)?;
        }
    }
    (total > 0).then_some(total)
}

/// Number of performance cores to pin PyTorch/BLAS threads to, when known.
pub fn p_core_count() -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("sysctl").args(["-n", "hw.perflevel0.physicalcpu"]).output().ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse::<usize>().ok().filter(|&n| n > 0)
    }
    #[cfg(target_os = "linux")]
    {
        std::env::var("TTS_CPUS").ok().and_then(|s| parse_cpu_list(&s))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

struct InnerVoice {
    child: std::process::Child,
    cfg: Option<PathBuf>,
}

impl InnerVoice {
    fn stop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(cfg) = self.cfg.take() {
            let _ = std::fs::remove_file(cfg);
        }
    }
}

static STOP_VOICE: AtomicBool = AtomicBool::new(false);
static ACTIVE_VOICES: Mutex<Vec<Weak<Mutex<Option<InnerVoice>>>>> = Mutex::new(Vec::new());

/// A running helper service (GPT-SoVITS or MLX); kills the child and deletes any temp config on drop.
pub struct Voice(Arc<Mutex<Option<InnerVoice>>>);

impl Drop for Voice {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut inner) = guard.take() {
                inner.stop();
            }
        }
    }
}

/// Stop any running or starting helper services (GPT-SoVITS / MLX) immediately (safe on SIGTERM/SIGINT or exit
/// even while `start_voice()` / `start_mlx()` is still waiting for HTTP readiness).
pub fn shutdown_voice() {
    STOP_VOICE.store(true, Ordering::SeqCst);
    let weaks = ACTIVE_VOICES.lock().ok().map(|mut g| std::mem::take(&mut *g)).unwrap_or_default();
    for weak in weaks {
        if let Some(arc) = weak.upgrade() {
            if let Ok(mut guard) = arc.lock() {
                if let Some(mut inner) = guard.take() {
                    inner.stop();
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PortState {
    Free,
    Gsv,
    Busy,
}

fn probe_http_contains(port: u16, path: &str, needle: &[u8]) -> PortState {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut s) = TcpStream::connect_timeout(&addr, Duration::from_millis(500)) else {
        return PortState::Free;
    };
    let _ = s.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = s.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return PortState::Busy;
    }
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    while buf.len() < 262_144 {
        match s.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(needle.len()).any(|w| w == needle) {
                    return PortState::Gsv;
                }
            }
            Err(_) => break,
        }
    }
    if buf.windows(needle.len()).any(|w| w == needle) { PortState::Gsv } else { PortState::Busy }
}

pub(crate) fn probe_gsv_port(port: u16) -> PortState {
    probe_http_contains(port, "/openapi.json", b"/tts")
}

pub(crate) fn pick_free_port() -> Result<u16> {
    let l = TcpListener::bind(("127.0.0.1", 0)).context("allocating an ephemeral port for voice service")?;
    Ok(l.local_addr()?.port())
}

fn tail_lines(path: &Path, n: usize) -> String {
    let Ok(bytes) = std::fs::read(path) else { return String::new() };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// Start GPT-SoVITS (thread-safe; never mutates process env) unless `TTS_URL` is already set or no local
/// installation is present. Returns `Ok(Some((guard, url)))`, where `guard` is `None` when reusing an already-running
/// GPT-SoVITS instance.
pub fn start_voice() -> Result<Option<(Option<Voice>, String)>> {
    if STOP_VOICE.load(Ordering::SeqCst) {
        bail!("voice service startup cancelled");
    }
    if std::env::var("TTS_URL").is_ok_and(|u| !u.trim().is_empty()) {
        return Ok(None);
    }
    let Some(gsv) = find_gsv() else {
        return Ok(None);
    };
    let req_port_s = crate::env("GSV_PORT", "9880");
    let req_port: u16 = req_port_s.trim().parse().with_context(|| format!("invalid GSV_PORT: {req_port_s}"))?;
    let port = match probe_gsv_port(req_port) {
        PortState::Gsv => {
            let url = format!("http://127.0.0.1:{req_port}/tts");
            crate::log!("voice service already listening on port {req_port}: reusing it");
            return Ok(Some((None, url)));
        }
        PortState::Busy => {
            let free = pick_free_port()?;
            crate::log!("port {req_port} is in use by another service; switching voice service to port {free}");
            free
        }
        PortState::Free => req_port,
    };
    // Preserve venv symlink (unlike canonicalize) so Python still finds pyvenv.cfg when launched from gsv.dir.
    let py = std::path::absolute(&gsv.python).with_context(|| format!("resolving {}", gsv.python.display()))?;
    let cfg = std::env::temp_dir().join(format!("yinyue-gsv-{}-{port}.yaml", std::process::id()));
    std::fs::copy(&gsv.config, &cfg).with_context(|| format!("copying {}", gsv.config.display()))?;
    let log_dir = data_dir().join("logs");
    if let Err(e) = std::fs::create_dir_all(&log_dir) {
        let _ = std::fs::remove_file(&cfg);
        return Err(e).with_context(|| format!("creating {}", log_dir.display()));
    }
    let log_path = log_dir.join("voice.log");
    let log = match std::fs::File::create(&log_path) {
        Ok(f) => f,
        Err(e) => {
            let _ = std::fs::remove_file(&cfg);
            return Err(e).with_context(|| format!("creating {}", log_path.display()));
        }
    };
    let tts_cpus = crate::env("TTS_CPUS", "");
    let mut cmd = if cfg!(target_os = "linux") && !tts_cpus.is_empty() {
        let mut c = std::process::Command::new("taskset");
        c.args(["-c", &tts_cpus]).arg(&py);
        c
    } else {
        std::process::Command::new(&py)
    };
    let port_s = port.to_string();
    cmd.current_dir(&gsv.dir)
        .args(["api_v2.py", "-a", "127.0.0.1", "-p", &port_s, "-c"])
        .arg(&cfg)
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        .stdout(log.try_clone()?)
        .stderr(log);
    let threads = std::env::var("TTS_THREADS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or_else(p_core_count);
    if let Some(n) = threads {
        let n_s = n.to_string();
        for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"] {
            cmd.env(k, &n_s);
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    // Hold ACTIVE_VOICES across the cancel check + spawn + registration so shutdown_voice() can never race a spawn.
    let voice = {
        let mut active = ACTIVE_VOICES.lock().unwrap_or_else(|e| e.into_inner());
        if STOP_VOICE.load(Ordering::SeqCst) {
            let _ = std::fs::remove_file(&cfg);
            bail!("voice service startup cancelled");
        }
        let child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = std::fs::remove_file(&cfg);
                return Err(e).context("starting the voice service");
            }
        };
        drop(cmd); // release parent's voice.log fd right away so tail_lines sees flushed output
        let inner = Arc::new(Mutex::new(Some(InnerVoice { child, cfg: Some(cfg) })));
        active.push(Arc::downgrade(&inner));
        Voice(inner)
    };
    let th = threads.map_or(String::new(), |n| format!(" ({n} threads)"));
    crate::log!("voice service starting on port {port}{th} (log: {})", log_path.display());
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let t = Instant::now();
    while TcpStream::connect_timeout(&addr, Duration::from_millis(500)).is_err() {
        if STOP_VOICE.load(Ordering::SeqCst) {
            bail!("voice service startup cancelled");
        }
        let exited = {
            let mut guard = voice.0.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_mut() {
                Some(inner) => inner.child.try_wait()?,
                None => bail!("voice service startup cancelled"),
            }
        };
        if let Some(status) = exited {
            let tail = tail_lines(&log_path, 15);
            if tail.is_empty() {
                bail!("voice service exited ({status}); see {}", log_path.display());
            }
            bail!("voice service exited ({status}); last lines of {}:\n{tail}", log_path.display());
        }
        if t.elapsed() > Duration::from_secs(300) {
            let tail = tail_lines(&log_path, 15);
            if tail.is_empty() {
                bail!("voice service did not start within 5 minutes; see {}", log_path.display());
            }
            bail!("voice service did not start within 5 minutes; last lines of {}:\n{tail}", log_path.display());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    if STOP_VOICE.load(Ordering::SeqCst) {
        bail!("voice service startup cancelled");
    }
    crate::log!("voice service ready in {:.1}s", t.elapsed().as_secs_f32());
    Ok(Some((Some(voice), format!("http://127.0.0.1:{port}/tts"))))
}

/// Start the unified Apple Silicon MLX Metal GPU server (`tools/mlx_serve.py` / `mlx/mlx_serve.py`).
/// Returns `Ok(Some((guard, base_url)))` e.g. `"http://127.0.0.1:9890"`.
pub fn start_mlx() -> Result<Option<(Option<Voice>, String)>> {
    if STOP_VOICE.load(Ordering::SeqCst) {
        bail!("MLX service startup cancelled");
    }
    let Some(mlx) = find_mlx() else {
        return Ok(None);
    };
    let req_port_s = crate::env("MLX_PORT", "9890");
    let req_port: u16 = req_port_s.trim().parse().with_context(|| format!("invalid MLX_PORT: {req_port_s}"))?;
    let port = match probe_http_contains(req_port, "/health", b"yinyue-mlx") {
        PortState::Gsv => {
            let base = format!("http://127.0.0.1:{req_port}");
            crate::log!("MLX GPU server already listening on port {req_port}: reusing it");
            return Ok(Some((None, base)));
        }
        PortState::Busy => {
            let free = pick_free_port()?;
            crate::log!("port {req_port} is in use; switching MLX GPU server to port {free}");
            free
        }
        PortState::Free => req_port,
    };
    let py = std::path::absolute(&mlx.python).with_context(|| format!("resolving {}", mlx.python.display()))?;
    let script = std::path::absolute(&mlx.script).with_context(|| format!("resolving {}", mlx.script.display()))?;
    let log_dir = data_dir().join("logs");
    std::fs::create_dir_all(&log_dir).with_context(|| format!("creating {}", log_dir.display()))?;
    let log_path = log_dir.join("mlx.log");
    let log = std::fs::File::create(&log_path).with_context(|| format!("creating {}", log_path.display()))?;
    let port_s = port.to_string();
    let mut cmd = std::process::Command::new(&py);
    cmd.arg(&script)
        .args(["-a", "127.0.0.1", "-p", &port_s])
        .env("PYTHONUTF8", "1")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .stdout(log.try_clone()?)
        .stderr(log);
    let voice = {
        let mut active = ACTIVE_VOICES.lock().unwrap_or_else(|e| e.into_inner());
        if STOP_VOICE.load(Ordering::SeqCst) {
            bail!("MLX service startup cancelled");
        }
        let child = cmd.spawn().context("starting MLX GPU server")?;
        drop(cmd);
        let inner = Arc::new(Mutex::new(Some(InnerVoice { child, cfg: None })));
        active.push(Arc::downgrade(&inner));
        Voice(inner)
    };
    crate::log!("MLX Metal GPU server starting on port {port} (log: {})", log_path.display());
    let t = Instant::now();
    while probe_http_contains(port, "/health", b"yinyue-mlx") != PortState::Gsv {
        if STOP_VOICE.load(Ordering::SeqCst) {
            bail!("MLX service startup cancelled");
        }
        let exited = {
            let mut guard = voice.0.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_mut() {
                Some(inner) => inner.child.try_wait()?,
                None => bail!("MLX service startup cancelled"),
            }
        };
        if let Some(status) = exited {
            let tail = tail_lines(&log_path, 15);
            bail!("MLX server exited ({status}); last lines of {}:\n{tail}", log_path.display());
        }
        if t.elapsed() > Duration::from_secs(300) {
            let tail = tail_lines(&log_path, 15);
            bail!("MLX server did not start within 5 minutes; last lines of {}:\n{tail}", log_path.display());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    crate::log!("MLX Metal GPU server ready in {:.1}s", t.elapsed().as_secs_f32());
    Ok(Some((Some(voice), format!("http://127.0.0.1:{port}"))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_macos_app_resources_path() {
        assert!(is_macos_app_resources(Path::new("/Applications/Yinyue.app/Contents/Resources")));
        assert!(is_macos_app_resources(Path::new("/Users/me/dist/Yinyue.app/Contents/Resources")));
        assert!(!is_macos_app_resources(Path::new("/Users/me/yinyue-kiosk")));
        assert!(!is_macos_app_resources(Path::new("/Users/me/Yinyue-linux")));
        assert!(!is_macos_app_resources(Path::new("/Users/me/not-an-app/Contents/Resources")));
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_voice_kills_active_child_and_removes_temp_yaml() {
        let cfg = std::env::temp_dir().join(format!("yinyue-test-voice-{}.yaml", std::process::id()));
        std::fs::write(&cfg, b"test: true").unwrap();
        let child = std::process::Command::new("sleep").arg("30").spawn().unwrap();
        let inner = Arc::new(Mutex::new(Some(InnerVoice { child, cfg: Some(cfg.clone()) })));
        ACTIVE_VOICES.lock().unwrap().push(Arc::downgrade(&inner));
        let voice = Voice(inner);

        shutdown_voice();
        assert!(!cfg.exists(), "temp yaml should be deleted by shutdown_voice()");
        assert!(voice.0.lock().unwrap().is_none(), "active child should be stopped & cleared");
        drop(voice); // idempotent after shutdown_voice()
        STOP_VOICE.store(false, Ordering::SeqCst);
    }
}
