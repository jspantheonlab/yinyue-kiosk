//! Standalone offline model manifest and pure-Rust HTTPS downloader for iOS (iPhone 15 Pro Max / iPhone Duo).
//! Models are saved into the app's writable `Documents/models/` directory (also visible in iOS Files / Finder via
//! `UIFileSharingEnabled`) and reused completely offline forever after.
use anyhow::Result;
#[cfg(target_os = "ios")]
use anyhow::{bail, Context};
#[cfg(target_os = "ios")]
use std::io::{Read, Write};
#[cfg(target_os = "ios")]
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
pub struct ModelFile {
    pub rel_path: &'static str,
    pub label: &'static str,
    pub url: &'static str,
    pub approx_mb: u32,
}

#[derive(Clone, Debug)]
pub struct DownloadProgress {
    pub file_idx: usize,
    pub total_files: usize,
    pub label: String,
    pub bytes_done: u64,
    pub bytes_total: Option<u64>,
}

/// Pinned offline models required for 100% standalone on-device iOS inference (Metal GPU):
/// - Retrained younger-age 銀月 Wav2Lip (BN-folded FP16 safetensors, ~69 MB — bundled in .ipa, fallback download)
/// - Qwen3-1.7B-Q4_K_M GGUF + tokenizer (~1.1 GB)
/// - Qwen3-TTS-12Hz-0.6B-Base voice-cloning TTS (~1.2 GB)
/// - Whisper-tiny multilingual Mandarin/English ASR (~151 MB)
pub fn manifest() -> &'static [ModelFile] {
    const FILES: &[ModelFile] = &[
        ModelFile {
            rel_path: "models/wav2lip_gan.safetensors",
            label: "Wav2Lip (younger 銀月)",
            url: "https://github.com/jspantheonlab/yinyue-kiosk/releases/download/build-inputs/wav2lip_gan.safetensors",
            approx_mb: 70,
        },
        ModelFile {
            rel_path: "models/Qwen3-1.7B-Q4_K_M.gguf",
            label: "Qwen3-1.7B LLM (Q4)",
            url: "https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF/resolve/daeb8e2d528a760970442092f6bf1e55c3b659eb/Qwen3-1.7B-Q4_K_M.gguf",
            approx_mb: 1110,
        },
        ModelFile {
            rel_path: "models/Qwen3-1.7B-tokenizer.json",
            label: "Qwen3 tokenizer",
            url: "https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov/resolve/6f32d81e9deebeca30bb5490a7176cf4fa8c79e3/tokenizer.json",
            approx_mb: 11,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/config.json",
            label: "Qwen3-TTS config",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/config.json",
            approx_mb: 1,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/generation_config.json",
            label: "Qwen3-TTS gen config",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/generation_config.json",
            approx_mb: 1,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/vocab.json",
            label: "Qwen3-TTS vocab",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/vocab.json",
            approx_mb: 3,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/merges.txt",
            label: "Qwen3-TTS merges",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/merges.txt",
            approx_mb: 2,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/tokenizer_config.json",
            label: "Qwen3-TTS tok config",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/tokenizer_config.json",
            approx_mb: 1,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors",
            label: "Qwen3-TTS 0.6B weights",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/model.safetensors",
            approx_mb: 1180,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/config.json",
            label: "TTS codec config",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/speech_tokenizer/config.json",
            approx_mb: 1,
        },
        ModelFile {
            rel_path: "models/Qwen3-TTS-12Hz-0.6B-Base/speech_tokenizer/model.safetensors",
            label: "TTS codec weights",
            url: "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/resolve/5d83992436eae1d760afd27aff78a71d676296fc/speech_tokenizer/model.safetensors",
            approx_mb: 650,
        },
        ModelFile {
            rel_path: "models/whisper-tiny/config.json",
            label: "Whisper-tiny config",
            url: "https://huggingface.co/openai/whisper-tiny/resolve/main/config.json",
            approx_mb: 1,
        },
        ModelFile {
            rel_path: "models/whisper-tiny/tokenizer.json",
            label: "Whisper-tiny tokenizer",
            url: "https://huggingface.co/openai/whisper-tiny/resolve/main/tokenizer.json",
            approx_mb: 2,
        },
        ModelFile {
            rel_path: "models/whisper-tiny/model.safetensors",
            label: "Whisper-tiny ASR weights",
            url: "https://huggingface.co/openai/whisper-tiny/resolve/main/model.safetensors",
            approx_mb: 151,
        },
    ];
    FILES
}

/// True if `rel` exists and is non-empty in either the writable data dir (`Documents/`) or the app bundle.
pub fn file_present(rel: &str) -> bool {
    let p = crate::bundle::resolve_model_path(rel);
    std::fs::metadata(&p).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Subset of manifest files not yet downloaded or bundled locally.
pub fn missing_files() -> Vec<&'static ModelFile> {
    manifest().iter().filter(|f| !file_present(f.rel_path)).collect()
}

pub fn missing_approx_mb() -> u32 {
    missing_files().iter().map(|f| f.approx_mb).sum()
}

/// Download all missing offline models into `bundle::data_dir()` (iOS `Documents/`) with live progress callbacks.
#[cfg(target_os = "ios")]
pub fn download_missing(mut on_progress: impl FnMut(DownloadProgress)) -> Result<()> {
    let todo = missing_files();
    if todo.is_empty() {
        return Ok(());
    }
    let root = crate::bundle::data_dir();
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .user_agent("Yinyue-iOS/0.1")
        .build()
        .context("building HTTP client")?;
    let total = todo.len();
    for (idx, item) in todo.iter().enumerate() {
        let dest = root.join(item.rel_path);
        download_one(&client, item, &dest, idx, total, &mut on_progress)?;
    }
    Ok(())
}

#[cfg(target_os = "ios")]
fn download_one(
    client: &reqwest::blocking::Client,
    item: &ModelFile,
    dest: &Path,
    idx: usize,
    total: usize,
    on_progress: &mut impl FnMut(DownloadProgress),
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("mkdir {}", parent.display()))?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", dest.display()));
    let mut resp = client.get(item.url).send().with_context(|| format!("GET {}", item.url))?;
    if !resp.status().is_success() {
        bail!("HTTP {} downloading {}", resp.status(), item.label);
    }
    let bytes_total = resp.content_length();
    let mut out = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    let mut buf = vec![0u8; 64 * 1024];
    let mut bytes_done = 0u64;
    let mut last_emit = std::time::Instant::now() - std::time::Duration::from_secs(1);
    loop {
        let n = resp.read(&mut buf).with_context(|| format!("reading {}", item.label))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        bytes_done += n as u64;
        if last_emit.elapsed() >= std::time::Duration::from_millis(120) {
            last_emit = std::time::Instant::now();
            on_progress(DownloadProgress {
                file_idx: idx + 1,
                total_files: total,
                label: item.label.into(),
                bytes_done,
                bytes_total,
            });
        }
    }
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp, dest).with_context(|| format!("rename to {}", dest.display()))?;
    on_progress(DownloadProgress {
        file_idx: idx + 1,
        total_files: total,
        label: item.label.into(),
        bytes_done,
        bytes_total: bytes_total.or(Some(bytes_done)),
    });
    Ok(())
}

#[cfg(not(target_os = "ios"))]
#[allow(dead_code)]
pub fn download_missing(_on_progress: impl FnMut(DownloadProgress)) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_entries_have_valid_https_urls_and_model_paths() {
        let m = manifest();
        assert!(m.len() >= 10);
        for f in m {
            assert!(f.rel_path.starts_with("models/"), "bad path: {}", f.rel_path);
            assert!(f.url.starts_with("https://"), "bad url: {}", f.url);
            assert!(!f.label.is_empty());
        }
        assert!(m.iter().any(|f| f.rel_path == "models/wav2lip_gan.safetensors"));
        assert!(m.iter().any(|f| f.rel_path == "models/Qwen3-1.7B-Q4_K_M.gguf"));
        assert!(m.iter().any(|f| f.rel_path == "models/Qwen3-TTS-12Hz-0.6B-Base/model.safetensors"));
        assert!(m.iter().any(|f| f.rel_path == "models/whisper-tiny/model.safetensors"));
    }
}
