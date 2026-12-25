//! Desktop-app startup: locate bundle resources (flat folder or macOS `.app`), apply `kiosk.env`,
//! resolve a writable data dir for logs/cache, and detect the in-process Apple Silicon Metal backend.
use anyhow::Result;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static IN_APP_BUNDLE: AtomicBool = AtomicBool::new(false);

/// Resolve the bundle root (`exe_dir` or macOS `../Resources` when `models/` lives there), `cd` into it,
/// apply `kiosk.env` defaults (only for unset vars), initialize file logging, and return the working dir.
/// Call first at startup while the process is still single-threaded.
pub fn enter() -> Result<PathBuf> {
    let root = if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) {
        #[cfg(target_os = "ios")]
        {
            // iOS .app bundle is read-only & signed; assets live directly beside the executable inside Yinyue.app/,
            // while writable models, logs, and caches live in $HOME/Documents.
            IN_APP_BUNDLE.store(true, Ordering::Relaxed);
            std::env::set_current_dir(&exe_dir)?;
            exe_dir
        }
        #[cfg(not(target_os = "ios"))]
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
    #[cfg(target_os = "ios")]
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        // Documents/ is backed up and exposed to Files.app / Finder USB File Sharing (UIFileSharingEnabled).
        return PathBuf::from(home).join("Documents");
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home).join("Library/Application Support/Yinyue");
    }
    #[cfg(windows)]
    if let Some(dir) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir).join("Yinyue");
    }
    #[cfg(not(any(target_os = "ios", target_os = "macos", windows)))]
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

/// Resolve a model/asset path, preferring the writable user data dir (e.g. iOS `Documents/models/...`)
/// over the read-only app bundle or current working directory when present.
pub fn resolve_model_path(rel: &str) -> PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    let in_data = data_dir().join(p);
    if in_data.exists() {
        return in_data;
    }
    p.to_path_buf()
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

/// True on Apple Silicon (macOS arm64 or iOS) when pure-Rust Candle Metal weights are used.
#[allow(dead_code)]
pub fn use_metal() -> bool {
    #[cfg(target_os = "ios")]
    {
        true
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let backend = crate::env("BACKEND", "auto");
        if backend.eq_ignore_ascii_case("openvino") {
            return false;
        }
        let gguf = resolve_model_path(&crate::env("METAL_LLM_MODEL", crate::metal::DEFAULT_LLM_GGUF));
        let tok = resolve_model_path(&crate::env("METAL_LLM_TOKENIZER", crate::metal::DEFAULT_LLM_TOKENIZER));
        let tts = resolve_model_path(&crate::env("METAL_TTS_MODEL", crate::metal::DEFAULT_TTS_DIR));
        let has_llm = gguf.is_file() && tok.is_file();
        let has_tts = tts.join("model.safetensors").is_file();
        if backend.eq_ignore_ascii_case("metal") {
            return has_llm || has_tts;
        }
        has_llm && has_tts
    }
    #[cfg(not(any(target_os = "ios", all(target_os = "macos", target_arch = "aarch64"))))]
    {
        false
    }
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
}
