//! Desktop-app startup: run from the bundle folder (so a double-click works), default settings from kiosk.env, and
//! the bundled GPT-SoVITS voice service (gsv/), started with the app and stopped with it.
use anyhow::{bail, Context, Result};
use std::path::Path;
use std::time::{Duration, Instant};

/// Change to the bundle folder (the exe's folder, when it holds models/) and apply kiosk.env: KEY=VALUE lines that
/// set what the environment does not. Call first, while the process is still single-threaded.
pub fn enter() -> Result<()> {
    if let Some(dir) = std::env::current_exe()?.parent() {
        if dir.join("models").is_dir() {
            std::env::set_current_dir(dir)?;
        }
    }
    if let Ok(text) = std::fs::read_to_string("kiosk.env") {
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
            if let Some((k, v)) = line.split_once('=') {
                if std::env::var_os(k.trim()).is_none() {
                    // SAFETY: called at the top of main, before any other thread exists
                    unsafe { std::env::set_var(k.trim(), v.trim()) };
                }
            }
        }
    }
    Ok(())
}

/// The running voice service; stopped when dropped.
pub struct Voice(std::process::Child);

impl Drop for Voice {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Start gsv/ (GPT-SoVITS with its own Python) unless TTS_URL already points at a service, wait until it listens,
/// and set TTS_URL for the server. Its output goes to logs/voice.log.
pub fn start_voice() -> Result<Option<Voice>> {
    let dir = Path::new("gsv");
    if !dir.is_dir() || std::env::var("TTS_URL").is_ok_and(|u| !u.is_empty()) {
        return Ok(None);
    }
    let port = crate::env("GSV_PORT", "9880");
    let url = format!("http://127.0.0.1:{port}/tts");
    if std::net::TcpStream::connect(("127.0.0.1", port.parse::<u16>()?)).is_ok() {
        // left running by an earlier run that was killed rather than closed: use it
        crate::log!("voice service already listening on port {port}: using it");
        unsafe { std::env::set_var("TTS_URL", &url) }; // SAFETY: still single-threaded
        return Ok(None);
    }
    let py = dir.join(if cfg!(windows) { "python/python.exe" } else { "python/bin/python3" }).canonicalize().context("gsv/python")?;
    let cfg = std::env::temp_dir().join(format!("yinyue-gsv-{}.yaml", std::process::id()));
    std::fs::copy(dir.join("tts.yaml"), &cfg).context("gsv/tts.yaml")?; // api_v2 rewrites its config file
    std::fs::create_dir_all("logs")?;
    let log = std::fs::File::create("logs/voice.log")?;
    let tts_cpus = crate::env("TTS_CPUS", "");
    let mut cmd = if cfg!(target_os = "linux") && !tts_cpus.is_empty() {
        // P-cores only on hybrid Intel CPUs: with threads on busy E-cores it drops below real time
        let mut c = std::process::Command::new("taskset");
        c.args(["-c", &tts_cpus]).arg(&py);
        c
    } else {
        std::process::Command::new(&py)
    };
    cmd.current_dir(dir.join("GPT-SoVITS"))
        .args(["api_v2.py", "-a", "127.0.0.1", "-p", &port, "-c"])
        .arg(&cfg)
        .stdout(log.try_clone()?)
        .stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no second console window
    }
    let mut child = Voice(cmd.spawn().context("starting the voice service")?);
    crate::log!("voice service starting on port {port} (log: logs/voice.log)");
    let t = Instant::now();
    while std::net::TcpStream::connect(("127.0.0.1", port.parse::<u16>()?)).is_err() {
        if let Some(status) = child.0.try_wait()? {
            bail!("the voice service exited ({status}); see logs/voice.log");
        }
        if t.elapsed() > Duration::from_secs(300) {
            bail!("the voice service did not start within 5 minutes; see logs/voice.log");
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    crate::log!("voice service ready in {:.0}s", t.elapsed().as_secs_f32());
    // SAFETY: no other thread reads or writes the environment yet (models load after this)
    unsafe { std::env::set_var("TTS_URL", url) };
    Ok(Some(child))
}
