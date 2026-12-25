#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod asr;
mod bundle;
mod genai;
mod lipsync;
mod mel;
mod native;
mod ov;
mod prereq;
mod stream;
mod telemetry;
mod textinput;
mod vad;

use anyhow::{bail, Context, Result};
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::State,
    response::Html,
    routing::get,
    Router,
};
use lipsync::{Avatar, Engine, Lipsync, FPS};
use opentelemetry::trace::{Span, TraceContextExt, Tracer};
use opentelemetry::{global, Context as Otel, KeyValue};
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const CHUNK: usize = mel::SR as usize / 10; // feed audio in 100 ms pieces, like a streaming TTS would

pub(crate) fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

/// Decode a WAV (any rate/channels, int or float) to mono 16 kHz f32.
fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>> {
    let (mono, sr) = read_wav(bytes)?;
    Ok(to_16k(&mono, sr))
}

/// WAV bytes -> (mono f32, sample rate).
fn read_wav(bytes: &[u8]) -> Result<(Vec<f32>, u32)> {
    let mut r = hound::WavReader::new(std::io::Cursor::new(bytes))?;
    let spec = r.spec();
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 / scale)).collect::<Result<_, _>>()?
        }
    };
    let ch = spec.channels as usize;
    let mono: Vec<f32> = raw.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect();
    Ok((mono, spec.sample_rate))
}

/// Resample mono audio to 16 kHz for the mel features.
fn to_16k(mono: &[f32], sr: u32) -> Vec<f32> {
    resample(mono, sr, mel::SR)
}

fn resample(mono: &[f32], sr: u32, to: u32) -> Vec<f32> {
    if sr == to || mono.is_empty() {
        return mono.to_vec();
    }
    // shortcut: linear resampling; fine for mel features and for 24k->48k playback (an exact 2x); use a sinc resampler for odd ratios
    let ratio = sr as f64 / to as f64;
    let n = (mono.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let p = i as f64 * ratio;
            let (j, f) = (p as usize, p.fract() as f32);
            mono[j] * (1.0 - f) + mono.get(j + 1).copied().unwrap_or(mono[j]) * f
        })
        .collect()
}

fn jpeg(img: &image::RgbImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85).encode_image(img)?;
    Ok(buf)
}

pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = term {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    #[cfg(windows)]
    if args.len() > 1 {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn AttachConsole(dw_process_id: u32) -> i32;
        }
        // SAFETY: attaches CLI subcommands to the caller's cmd/PowerShell console when built with windows_subsystem = "windows".
        unsafe {
            AttachConsole(u32::MAX);
        }
    }
    if matches!(args.get(1).map(String::as_str), None | Some("app") | Some("check")) {
        bundle::enter()?; // bundle folder + kiosk.env + log file, before anything reads the environment
    }
    match args.get(1).map(String::as_str) {
        Some("check") => {
            let avatar = args.get(2).cloned().unwrap_or_else(|| env("AVATAR", "assets/fox7.json"));
            let report = prereq::run(&avatar);
            report.print();
            if !report.ok() {
                bail!("prerequisite checks failed");
            }
        }
        Some("mel") if args.len() == 4 => {
            let mut m = mel::MelStream::new();
            for c in decode_wav(&std::fs::read(&args[2])?)?.chunks(CHUNK) {
                m.push(c);
            }
            m.finish();
            let flat: Vec<u8> = m.cols.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&args[3], flat)?;
            println!("{} cols", m.cols.len());
        }
        Some("render") if args.len() == 5 => render(&args[2], &args[3], &args[4])?,
        Some("serve") if args.len() >= 3 => {
            let port = args.get(3).map(String::as_str).unwrap_or("8080");
            tokio::runtime::Runtime::new()?.block_on(serve(&args[2], port))?;
        }
        // the desktop app (also what a double-click runs): opens window immediately, loads models + voice in parallel
        Some("app") | None => {
            env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init(); // gpui reports window / GPU problems here
            let _otel = telemetry::init()?;
            let avatar = args.get(2).cloned().unwrap_or_else(|| env("AVATAR", "assets/fox7.json"));
            let report = prereq::run(&avatar);
            report.print();
            let initial_av = Avatar::load(&avatar).map(Arc::new).ok();
            let rt = tokio::runtime::Runtime::new()?;
            let port = env("PORT", "8090");
            let web_started = Arc::new(AtomicBool::new(false));
            native::run(report, avatar, initial_av, rt.handle().clone(), move |report, av_path, existing_av, loader, rt| {
                if !report.ok() {
                    return;
                }
                let av = match existing_av {
                    Some(av) => {
                        loader.step(native::Step::Avatar, native::StepState::Done(format!("{} frames", av.len())));
                        av
                    }
                    None => {
                        loader.step(native::Step::Avatar, native::StepState::Running("Loading avatar…".into()));
                        match Avatar::load(&av_path) {
                            Ok(av) => {
                                let av = Arc::new(av);
                                loader.step(native::Step::Avatar, native::StepState::Done(format!("{} frames", av.len())));
                                loader.avatar(av.clone());
                                av
                            }
                            Err(e) => {
                                let msg = format!("{e:#}");
                                loader.step(native::Step::Avatar, native::StepState::Failed(msg.clone()));
                                loader.failed(msg);
                                return;
                            }
                        }
                    }
                };
                match load_models(av, &report.devices, None, &|s, st| loader.step(s, st), &|v| loader.set_voice(v), &|| loader.is_stopped()) {
                    Ok(app) => {
                        if loader.is_stopped() {
                            loader.clear_voice();
                            return;
                        }
                        if port != "0" && !web_started.swap(true, Ordering::SeqCst) {
                            let (a, p) = (app.clone(), port.clone());
                            rt.spawn(async move {
                                if let Err(e) = serve_app(a, &p).await {
                                    crate::log!("web page (port {p}): {e:#}");
                                }
                            });
                        }
                        loader.ready(app);
                    }
                    Err(e) => {
                        loader.clear_voice();
                        if !loader.is_stopped() {
                            let msg = format!("{e:#}");
                            crate::log!("startup failed: {msg}");
                            loader.failed(msg);
                        }
                    }
                }
            })?;
        }
        _ => bail!(
            "usage: avatar [app [avatar.json]] | check [avatar.json] | mel <in.wav> <out.f32> | render <avatar.json> <in.wav> <out.mp4> | serve <avatar.json> [port]\n env: OV_DEVICE=AUTO|CPU|GPU|NPU, W2L_MODEL, SR_MODEL (\"\" = off), SR_DEVICE, OV_CACHE_DIR"
        ),
    }
    Ok(())
}

/// Lip-sync engine from resolved devices: W2L model on `dev.ov`, plus the optional upscaler and model cache.
fn engine(model: &str, dev: &prereq::Devices) -> Result<Engine> {
    let sr = dev.sr.as_ref().map(|(m, d)| (m.as_str(), d.as_str()));
    Engine::new(model, &dev.ov, sr, dev.cache_dir.as_deref())
}

/// Offline check of the streaming path: wav -> chunks -> frames -> ffmpeg mp4.
fn render(avatar: &str, wav: &str, out: &str) -> Result<()> {
    let dev = prereq::run(avatar).devices;
    let model = env("W2L_MODEL", "models/wav2lip_gan.xml");
    let av = Avatar::load(avatar)?;
    let mut eng = engine(&model, &dev)?;
    let (w, h) = av.pic_size();
    let mut ff = std::process::Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &FPS.to_string(), "-i", "-", "-i", wav])
        .args(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", out])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .context("ffmpeg not found (mise use -g ffmpeg)")?;
    let stdin = ff.stdin.as_mut().unwrap();
    let pcm = decode_wav(&std::fs::read(wav)?)?;
    let mut ls = Lipsync::new(0);
    let t0 = std::time::Instant::now();
    let mut n = 0;
    let chunks: Vec<_> = pcm.chunks(CHUNK).collect();
    for (i, c) in chunks.iter().enumerate() {
        ls.mel.push(c);
        for (_, f) in ls.drain(&mut eng, &av, i + 1 == chunks.len())? {
            stdin.write_all(f.as_raw())?;
            n += 1;
        }
    }
    drop(ff.stdin.take());
    ff.wait()?;
    let secs = t0.elapsed().as_secs_f32();
    println!(
        "{n} frames for {:.1}s audio in {secs:.2}s ({:.1} fps) on {}{}",
        pcm.len() as f32 / mel::SR as f32,
        n as f32 / secs,
        dev.ov,
        if eng.has_sr() { " + upscaler" } else { "" }
    );
    Ok(())
}

const SYSTEM: &str = "You are Yinyue (銀月), a friendly digital receptionist on a kiosk screen. \
Your replies are spoken aloud, so answer in one to three short conversational sentences. \
No lists, no markdown, no emoji. Always reply in the language the visitor speaks. \
You have no access to maps, the internet or local information: never invent addresses, prices or facts, say you are not sure instead.";
/// SYSTEM for a Mandarin kiosk (TTS_LANG=chinese): a small LLM follows a Chinese prompt much better for Chinese replies.
const SYSTEM_ZH: &str = "你是銀月，一位在自助服务屏幕上的亲切数字接待员。你的回答会被朗读出来，所以请用一到三句简短口语化的简体中文回答。\
不要使用列表、Markdown、表情符号或英文单词。你无法使用地图、互联网或本地信息：绝不要编造地址、店名、价格或事实，不确定时请直接说不确定。";
/// The system prompt plus the relevant sections of the knowledge pack (`KNOWLEDGE`, default `assets/knowledge/fanren.md`;
/// `""` = none). By default selects only sections matching `query` plus 银月's core identity (3-7x smaller prompt ->
/// much faster TTFT on CPU and GPU); set `KNOWLEDGE_FULL=1` to always send the entire file.
fn system_prompt(zh: bool, query: &str) -> String {
    let base = if zh { SYSTEM_ZH } else { SYSTEM };
    match std::fs::read_to_string(env("KNOWLEDGE", "assets/knowledge/fanren.md")) {
        Ok(k) if !k.trim().is_empty() => {
            let selected = select_knowledge(&k, query);
            format!(
                "{base}\n\n{}\n\n{selected}",
                if zh {
                    "关于你自己和《凡人修仙传》的问题，请依据下面的资料回答，资料里没有的就说不确定："
                } else {
                    "For questions about yourself and the story you come from, answer from these notes, and say you are not sure if they do not cover it:"
                },
            )
        }
        _ => base.to_string(),
    }
}

/// Extract Chinese character bigrams and ASCII words (>=2 chars) for lightweight section matching.
fn query_terms(query: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let chars: Vec<char> = query.chars().collect();
    for w in chars.windows(2) {
        if !w[0].is_ascii() && !w[1].is_ascii() && !w[0].is_whitespace() && !w[1].is_whitespace() {
            let s: String = w.iter().collect();
            if !terms.contains(&s) {
                terms.push(s);
            }
        }
    }
    let mut word = String::new();
    for c in query.chars() {
        if c.is_ascii_alphanumeric() {
            word.push(c.to_ascii_lowercase());
        } else if word.len() >= 2 {
            if !terms.contains(&word) {
                terms.push(std::mem::take(&mut word));
            } else {
                word.clear();
            }
        } else {
            word.clear();
        }
    }
    if word.len() >= 2 && !terms.contains(&word) {
        terms.push(word);
    }
    terms
}

/// Select the most relevant `## ` sections of a markdown knowledge pack for `query`, keeping a compact core
/// identity bullet so persona stays consistent even on short greetings or unrelated questions.
fn select_knowledge(md: &str, query: &str) -> String {
    let trimmed = md.trim();
    if env("KNOWLEDGE_FULL", "") == "1" || query.trim().is_empty() || trimmed.chars().count() <= 400 {
        return trimmed.to_string();
    }
    let mut sections: Vec<(&str, &str)> = Vec::new(); // (heading, full_section)
    let mut rest = trimmed;
    while let Some(pos) = rest.find("\n## ") {
        let after = &rest[pos + 1..];
        let next = after[3..].find("\n## ").map(|n| n + 3).unwrap_or(after.len());
        let sec = after[..next].trim();
        let heading = sec.lines().next().unwrap_or("");
        sections.push((heading, sec));
        rest = &after[next..];
    }
    if sections.is_empty() {
        return trimmed.to_string();
    }

    let q_lower = query.to_ascii_lowercase();
    let terms = query_terms(query);
    let asks_self = ["你自己", "介绍", "你是谁", "叫什么", "本名", "身份", "银月", "銀月", "玲珑", "狐", "狼", "器灵", "who are you", "yourself", "yinyue"]
        .iter()
        .any(|k| q_lower.contains(k));

    let mut scored: Vec<(usize, usize)> = sections
        .iter()
        .enumerate()
        .map(|(i, (heading, body))| {
            let h_low = heading.to_ascii_lowercase();
            let b_low = body.to_ascii_lowercase();
            let mut score = 0usize;
            for t in &terms {
                if h_low.contains(t.as_str()) {
                    score += 3;
                } else if b_low.contains(t.as_str()) {
                    score += 1;
                }
            }
            if asks_self && heading.contains("银月") {
                score += 6;
            }
            (i, score)
        })
        .filter(|(_, s)| *s > 0)
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut chosen: Vec<usize> = scored.into_iter().take(2).map(|(i, _)| i).collect();
    chosen.sort_unstable();

    let mut out = Vec::new();
    let self_idx = sections.iter().position(|(h, _)| h.contains("银月"));
    if let Some(si) = self_idx {
        if !chosen.contains(&si) {
            if let Some(id_line) = sections[si].1.lines().find(|l| l.trim_start().starts_with("- ")) {
                out.push(format!("## 银月（简介）\n{id_line}"));
            }
        }
    }
    for i in chosen {
        out.push(sections[i].1.to_string());
    }
    if out.is_empty() {
        trimmed.lines().take(6).collect::<Vec<_>>().join("\n")
    } else {
        out.join("\n\n")
    }
}
const MAX_HISTORY: usize = 12; // messages kept per session, bounds prompt size and memory

pub struct App {
    eng: Mutex<Engine>, // lip-sync; sessions take turns (kiosk = one user)
    av: Arc<Avatar>,
    idle_jpeg: Vec<u8>,
    llm: Mutex<LlmBackend>,
    asr: Mutex<AsrBackend>,
    tts: Mutex<Speaker>,
    devices: prereq::Devices,
    tts_device: String,
    zh: bool,
}

enum LlmBackend {
    Ov(genai::Llm),
    Http { url: String, model: String, api_key: String },
}

impl LlmBackend {
    fn chat(&mut self, messages: &serde_json::Value, max_new_tokens: usize, on_text: impl FnMut(&str) -> bool) -> Result<()> {
        match self {
            LlmBackend::Ov(llm) => llm.chat(messages, max_new_tokens, on_text),
            LlmBackend::Http { url, model, api_key } => http_chat_stream(url, model, api_key, messages, max_new_tokens, on_text),
        }
    }
}

enum AsrBackend {
    SenseVoice(asr::SenseVoice),
    Whisper(genai::Whisper),
    Http(String),
}

impl AsrBackend {
    fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        match self {
            AsrBackend::SenseVoice(sv) => sv.transcribe(pcm),
            AsrBackend::Whisper(w) => w.transcribe(pcm),
            AsrBackend::Http(url) => {
                let wav = encode_wav_16k(pcm)?;
                let body = http_post_bytes(url, "audio/wav", &wav)?;
                let v: serde_json::Value = serde_json::from_slice(&body).context("ASR JSON")?;
                Ok(v["text"].as_str().unwrap_or_default().trim().to_string())
            }
        }
    }

    fn label(&self) -> &'static str {
        match self {
            AsrBackend::SenseVoice(_) => "sensevoice",
            AsrBackend::Whisper(_) => "whisper",
            AsrBackend::Http(_) => "http-asr",
        }
    }
}

fn encode_wav_16k(pcm: &[f32]) -> Result<Vec<u8>> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: mel::SR,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut buf = std::io::Cursor::new(Vec::with_capacity(44 + pcm.len() * 2));
    {
        let mut w = hound::WavWriter::new(&mut buf, spec)?;
        for &s in pcm {
            w.write_sample((s.clamp(-1.0, 1.0) * 32767.0) as i16)?;
        }
        w.finalize()?;
    }
    Ok(buf.into_inner())
}

/// Text-to-speech: an OpenVINO model in-process, or a GPT-SoVITS api_v2 service (TTS_URL, see tools/gsv_serve.sh).
enum Speaker {
    Ov(genai::Tts, genai::Voice),
    Http { url: String, req: serde_json::Value },
}

impl Speaker {
    fn speak(&mut self, text: &str) -> Result<(Vec<f32>, u32)> {
        match self {
            Speaker::Ov(tts, voice) => tts.speak(text, voice),
            Speaker::Http { url, req } => {
                req["text"] = text.into();
                let (pcm, sr) = read_wav(&http_post(url, &req.to_string())?)?;
                Ok((genai::trim_silence(pcm, sr), sr))
            }
        }
    }
}

/// Minimal blocking HTTP/1.1 POST of JSON to a local service (`http://host:port/path`); returns the body.
fn http_post(url: &str, body: &str) -> Result<Vec<u8>> {
    http_post_bytes(url, "application/json", body.as_bytes())
}

fn connect_http(url: &str) -> Result<(std::net::TcpStream, String, String)> {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;
    let rest = url.strip_prefix("http://").with_context(|| format!("URL must start with http://: {url}"))?;
    let (host, path) = rest.split_once('/').map_or((rest, "/".to_string()), |(h, p)| (h, format!("/{p}")));
    let mut last_err = None;
    let mut stream = None;
    for addr in host.to_socket_addrs().with_context(|| format!("resolve {host}"))? {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(5)) {
            Ok(s) => {
                stream = Some(s);
                break;
            }
            Err(e) => last_err = Some(e),
        }
    }
    let s = stream
        .ok_or_else(|| last_err.map(anyhow::Error::from).unwrap_or_else(|| anyhow::anyhow!("no address for {host}")))
        .with_context(|| format!("connecting to {url}"))?;
    let _ = s.set_write_timeout(Some(Duration::from_secs(10)));
    let _ = s.set_read_timeout(Some(Duration::from_secs(120)));
    Ok((s, host.to_string(), path))
}

fn http_post_bytes(url: &str, content_type: &str, body: &[u8]) -> Result<Vec<u8>> {
    use std::io::Read;
    let (mut s, host, path) = connect_http(url)?;
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    s.write_all(body)?;
    let mut resp = Vec::new();
    s.read_to_end(&mut resp)?;
    let split = resp.windows(4).position(|w| w == b"\r\n\r\n").context("bad HTTP response")?;
    let head = String::from_utf8_lossy(&resp[..split]);
    anyhow::ensure!(head.starts_with("HTTP/1.1 200") || head.starts_with("HTTP/1.0 200"), "HTTP error ({url}): {}", String::from_utf8_lossy(&resp[..resp.len().min(300)]));
    if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(&resp[split + 4..])
    } else {
        Ok(resp[split + 4..].to_vec())
    }
}

fn decode_chunked(mut src: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let Some(crlf) = src.windows(2).position(|w| w == b"\r\n") else { break };
        let sz_str = std::str::from_utf8(&src[..crlf])?.split(';').next().unwrap_or("").trim();
        let n = usize::from_str_radix(sz_str, 16).context("bad chunk size")?;
        src = &src[crlf + 2..];
        if n == 0 || src.len() < n {
            break;
        }
        out.extend_from_slice(&src[..n]);
        src = src.get(n + 2..).unwrap_or(&[]);
    }
    Ok(out)
}

/// Extract streamed delta text from one OpenAI SSE `data: ...` line. Returns `Ok(None)` on `[DONE]`.
fn parse_sse_line(line: &str) -> Result<Option<String>> {
    let trimmed = line.trim();
    let Some(data) = trimmed.strip_prefix("data:") else {
        return Ok(Some(String::new()));
    };
    let data = data.trim();
    if data == "[DONE]" {
        return Ok(None);
    }
    let v: serde_json::Value = serde_json::from_str(data).context("bad SSE JSON")?;
    let piece = v["choices"][0]["delta"]["content"]
        .as_str()
        .or_else(|| v["choices"][0]["message"]["content"].as_str())
        .unwrap_or_default()
        .to_string();
    Ok(Some(piece))
}

/// Streaming OpenAI-compatible `/v1/chat/completions` client (works with `mlx_serve.py`, `mlx-lm`, `llama-server`, `ollama`).
fn http_chat_stream(
    url: &str,
    model: &str,
    api_key: &str,
    messages: &serde_json::Value,
    max_new_tokens: usize,
    mut on_text: impl FnMut(&str) -> bool,
) -> Result<()> {
    use std::io::{BufRead, BufReader, Read};
    let (mut s, host, path) = connect_http(url)?;
    let mut req = serde_json::json!({
        "messages": messages,
        "max_tokens": max_new_tokens,
        "stream": true,
        "temperature": 0.3,
        "chat_template_kwargs": { "enable_thinking": false }
    });
    if !model.is_empty() {
        req["model"] = model.into();
    }
    let body = req.to_string();
    let auth = if api_key.is_empty() { String::new() } else { format!("Authorization: Bearer {api_key}\r\n") };
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\n{auth}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )?;
    let mut reader = BufReader::new(s);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    anyhow::ensure!(
        status_line.starts_with("HTTP/1.1 200") || status_line.starts_with("HTTP/1.0 200"),
        "LLM service error ({url}): {}",
        status_line.trim()
    );
    let mut chunked = false;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if h.to_ascii_lowercase().starts_with("transfer-encoding:") && h.to_ascii_lowercase().contains("chunked") {
            chunked = true;
        }
    }
    let mut pending = Vec::<u8>::new();
    let mut feed_bytes = |bytes: &[u8], on_text: &mut dyn FnMut(&str) -> bool| -> Result<bool> {
        pending.extend_from_slice(bytes);
        while let Some(nl) = pending.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = pending.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            match parse_sse_line(&line)? {
                None => return Ok(false),
                Some(piece) if !piece.is_empty() => {
                    if !on_text(&piece) {
                        return Ok(false);
                    }
                }
                Some(_) => {}
            }
        }
        Ok(true)
    };
    if chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line)? == 0 {
                break;
            }
            let sz_str = sz_line.trim().split(';').next().unwrap_or("");
            if sz_str.is_empty() {
                continue;
            }
            let n = usize::from_str_radix(sz_str, 16).context("bad SSE chunk size")?;
            if n == 0 {
                break;
            }
            let mut buf = vec![0u8; n];
            reader.read_exact(&mut buf)?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
            if !feed_bytes(&buf, &mut on_text)? {
                break;
            }
        }
    } else {
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            match parse_sse_line(&line)? {
                None => break,
                Some(piece) if !piece.is_empty() => {
                    if !on_text(&piece) {
                        break;
                    }
                }
                Some(_) => {}
            }
            line.clear();
        }
    }
    Ok(())
}

/// Mandarin voice: TTS_LANG=chinese, the default when using an HTTP voice service (TTS_URL or bundled GPT-SoVITS).
fn zh_voice(has_http_tts: bool) -> bool {
    env("TTS_LANG", if has_http_tts { "chinese" } else { "" }) == "chinese"
}

/// `tts_url` set: GPT-SoVITS service cloning VOICE (default assets/voice/ref.wav, transcript in ref.txt, TTS_LANG zh).
/// Otherwise Kokoro with a stock voice (VOICE=voices/*.bin), or a Qwen3-TTS Base folder cloning VOICE=<ref.wav>
/// (24 kHz mono, transcript in <ref.txt> next to it; TTS_LANG e.g. chinese, default auto-detect).
fn tts(dir: &str, device: &str, tts_url: Option<&str>, cache_dir: Option<&str>) -> Result<Speaker> {
    let wav = env("VOICE", "assets/voice/ref.wav");
    let transcript = || std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt")).with_context(|| format!("transcript for {wav}"));
    if let Some(url) = tts_url.filter(|u| !u.trim().is_empty()) {
        let lang = if zh_voice(true) { "zh" } else { "auto" };
        let req = serde_json::json!({
            "text_lang": lang,
            "ref_audio_path": std::fs::canonicalize(&wav)?.to_string_lossy().trim_start_matches(r"\\?\"),
            "prompt_text": transcript()?.trim(),
            "prompt_lang": "zh",
            "text_split_method": "cut0",
            "parallel_infer": false,
            "media_type": "wav"
        });
        let mut sp = Speaker::Http { url: url.to_string(), req };
        sp.speak("你好。").context("TTS service warm-up")?; // also caches the reference on the service
        return Ok(sp);
    }
    let engine = genai::Tts::new(dir, device, cache_dir)?;
    if !std::path::Path::new(dir).join("openvino_talker_model.xml").exists() {
        return Ok(Speaker::Ov(engine, genai::Voice::Kokoro(genai::load_voice(&env("VOICE", &format!("{dir}/voices/af_heart.bin")))?)));
    }
    let (pcm, sr) = read_wav(&std::fs::read(&wav)?)?;
    let pcm = resample(&pcm, sr, 24000);
    let voice = genai::CloneVoice::new(&engine, &pcm, transcript()?.trim(), &env("TTS_LANG", ""))?;
    Ok(Speaker::Ov(engine, genai::Voice::Clone(voice)))
}

async fn serve(avatar: &str, port: &str) -> Result<()> {
    let _otel = telemetry::init()?;
    let report = prereq::run(avatar);
    report.print();
    let av = Arc::new(Avatar::load(avatar)?);
    let voice: Arc<Mutex<Option<bundle::Voice>>> = Arc::new(Mutex::new(None));
    let stop = Arc::new(AtomicBool::new(false));
    let (voice_cb, stop_cb) = (voice.clone(), stop.clone());
    let mut load = tokio::task::spawn_blocking(move || {
        load_models(
            av,
            &report.devices,
            None,
            &|_, _| {},
            &|v| {
                let mut slot = voice_cb.lock().unwrap();
                if stop_cb.load(Ordering::SeqCst) {
                    drop(v);
                } else {
                    *slot = Some(v);
                }
            },
            &|| stop_cb.load(Ordering::SeqCst),
        )
    });
    let app = tokio::select! {
        loaded = &mut load => match loaded? {
            Ok(a) => a,
            Err(e) => {
                drop(voice.lock().unwrap().take());
                bundle::shutdown_voice();
                return Err(e);
            }
        },
        _ = shutdown_signal() => {
            stop.store(true, Ordering::SeqCst);
            drop(voice.lock().unwrap().take());
            bundle::shutdown_voice();
            drop(_otel);
            std::process::exit(0);
        }
    };
    let res = tokio::select! {
        r = serve_app(app, port) => r,
        _ = shutdown_signal() => Ok(()),
    };
    drop(voice.lock().unwrap().take());
    bundle::shutdown_voice();
    res
}

/// Load every model using resolved `dev` and optional explicit `tts_url` (no `set_var`, keeps `av.canvas` lazy).
/// On Apple Silicon with MLX installed (`BACKEND=auto|mlx`), runs unified MLX Metal GPU server (LLM + Qwen3-TTS)
/// in parallel with OpenVINO CPU Wav2Lip + SenseVoiceSmall ASR. Otherwise runs OpenVINO + GPT-SoVITS in parallel.
pub fn load_models(
    av: Arc<Avatar>,
    dev: &prereq::Devices,
    tts_url: Option<String>,
    on_step: &(impl Fn(native::Step, native::StepState) + Sync),
    on_voice: &(impl Fn(bundle::Voice) + Sync),
    stopped: &(impl Fn() -> bool + Sync),
) -> Result<Arc<App>> {
    let t_all = std::time::Instant::now();
    let w2l_model = env("W2L_MODEL", "models/wav2lip_gan.xml");
    let llm_model = env("LLM_MODEL", "models/Qwen3-1.7B-int4-ov");
    let asr_model = {
        let v = env("ASR_MODEL", "");
        if !v.trim().is_empty() {
            v
        } else if asr::SenseVoice::is_model_dir("models/sensevoice-small-int8-ov") {
            "models/sensevoice-small-int8-ov".into()
        } else {
            "models/whisper-small-int8-ov".into()
        }
    };
    let tts_model = env("TTS_MODEL", "models/Kokoro-82M-int8-ov");
    let tts_dev = prereq::resolve_device(&env("TTS_DEVICE", "CPU"), &dev.available, &["CPU", "GPU"]).0;
    let cache_dir = dev.cache_dir.as_deref();
    let explicit_tts_url = tts_url.filter(|u| !u.trim().is_empty()).or_else(|| {
        let u = env("TTS_URL", "");
        (!u.trim().is_empty()).then_some(u)
    });
    let explicit_llm_url = {
        let u = env("LLM_URL", "");
        (!u.trim().is_empty()).then_some(u)
    };
    let explicit_asr_url = {
        let u = env("ASR_URL", "");
        (!u.trim().is_empty()).then_some(u)
    };
    let use_mlx = explicit_tts_url.is_none() && explicit_llm_url.is_none() && bundle::use_mlx();
    let has_gsv = !use_mlx && explicit_tts_url.is_none() && bundle::find_gsv().is_some();
    let abort = AtomicBool::new(false);
    let cancelled = || stopped() || abort.load(Ordering::Relaxed);

    let load_asr = || -> Result<AsrBackend> {
        if let Some(url) = &explicit_asr_url {
            return Ok(AsrBackend::Http(url.clone()));
        }
        if asr::SenseVoice::is_model_dir(&asr_model) {
            return Ok(AsrBackend::SenseVoice(asr::SenseVoice::new(&asr_model, &dev.asr, cache_dir)?));
        }
        Ok(AsrBackend::Whisper(genai::Whisper::new(&asr_model, &dev.asr, cache_dir)?))
    };

    if use_mlx {
        let (mlx_res, ov_res) = std::thread::scope(|s| {
            let mlx_h = s.spawn(|| -> Result<(LlmBackend, Speaker)> {
                on_step(native::Step::Llm, native::StepState::Running("Starting Apple Silicon MLX GPU…".into()));
                on_step(native::Step::Voice, native::StepState::Running("Starting MLX Qwen3-TTS…".into()));
                let started = bundle::start_mlx().inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Llm, native::StepState::Failed(format!("{e:#}")));
                    on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
                })?;
                let Some((guard, base_url)) = started else {
                    bail!("MLX runtime unavailable");
                };
                if let Some(v) = guard {
                    on_voice(v);
                }
                on_step(native::Step::Llm, native::StepState::Done("LLM ready (MLX Metal GPU)".into()));
                on_step(native::Step::Voice, native::StepState::Running("Warming up MLX voice…".into()));
                let t = std::time::Instant::now();
                let sp = tts(&tts_model, &tts_dev, Some(&format!("{base_url}/tts")), cache_dir).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("voice warmup ready in {:.1}s (MLX Metal GPU)", t.elapsed().as_secs_f32());
                on_step(native::Step::Voice, native::StepState::Done("Voice ready (MLX Metal GPU)".into()));
                let llm = LlmBackend::Http {
                    url: format!("{base_url}/v1/chat/completions"),
                    model: env("LLM_API_MODEL", ""),
                    api_key: String::new(),
                };
                Ok((llm, sp))
            });

            let ov_h = s.spawn(|| -> Result<Option<(Engine, AsrBackend)>> {
                on_step(native::Step::Lipsync, native::StepState::Running(format!("Loading lip-sync ({})…", dev.ov)));
                let t = std::time::Instant::now();
                let eng = engine(&w2l_model, dev).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Lipsync, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("lipsync loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.ov);
                on_step(native::Step::Lipsync, native::StepState::Done(format!("Lip-sync ready ({})", dev.ov)));
                if cancelled() {
                    return Ok(None);
                }
                on_step(native::Step::Asr, native::StepState::Running(format!("Loading speech recognition ({})…", dev.asr)));
                let t = std::time::Instant::now();
                let asr = load_asr().inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Asr, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("asr ({}) loaded in {:.1}s ({})", asr.label(), t.elapsed().as_secs_f32(), dev.asr);
                on_step(native::Step::Asr, native::StepState::Done(format!("ASR ready ({}, {})", asr.label(), dev.asr)));
                Ok(Some((eng, asr)))
            });

            (mlx_h.join().unwrap(), ov_h.join().unwrap())
        });
        let (llm, speaker) = mlx_res?;
        let Some((eng, asr)) = ov_res? else {
            bail!("startup cancelled");
        };
        let idle_jpeg = av.jpeg(0).to_vec();
        let app = Arc::new(App {
            eng: Mutex::new(eng),
            av,
            idle_jpeg,
            llm: Mutex::new(llm),
            asr: Mutex::new(asr),
            tts: Mutex::new(speaker),
            devices: dev.clone(),
            tts_device: "MLX".into(),
            zh: zh_voice(true),
        });
        crate::log!("models loaded in {:.1}s (MLX Metal GPU + {})", t_all.elapsed().as_secs_f32(), dev.ov);
        return Ok(app);
    }

    let (voice_res, ov_res) = std::thread::scope(|s| {
        let voice_h = s.spawn(|| -> Result<Option<(Speaker, bool)>> {
            if let Some(url) = &explicit_tts_url {
                on_step(native::Step::Voice, native::StepState::Running("Warming up voice…".into()));
                let t = std::time::Instant::now();
                let sp = tts(&tts_model, &tts_dev, Some(url.as_str()), cache_dir).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("voice warmup ready in {:.1}s", t.elapsed().as_secs_f32());
                on_step(native::Step::Voice, native::StepState::Done("Voice ready".into()));
                return Ok(Some((sp, true)));
            }
            if !has_gsv {
                return Ok(None);
            }
            on_step(native::Step::Voice, native::StepState::Running("Starting voice service…".into()));
            let started = bundle::start_voice().inspect_err(|e| {
                abort.store(true, Ordering::Relaxed);
                on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
            })?;
            let Some((guard, url)) = started else {
                return Ok(None);
            };
            if let Some(v) = guard {
                on_voice(v);
            }
            if cancelled() {
                return Ok(None);
            }
            on_step(native::Step::Voice, native::StepState::Running("Warming up voice…".into()));
            let t = std::time::Instant::now();
            let sp = tts(&tts_model, &tts_dev, Some(&url), cache_dir).inspect_err(|e| {
                abort.store(true, Ordering::Relaxed);
                on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
            })?;
            crate::log!("voice warmup ready in {:.1}s", t.elapsed().as_secs_f32());
            on_step(native::Step::Voice, native::StepState::Done("Voice ready".into()));
            Ok(Some((sp, true)))
        });

        let ov_h = s.spawn(|| -> Result<Option<(Engine, AsrBackend, LlmBackend)>> {
            on_step(native::Step::Lipsync, native::StepState::Running(format!("Loading lip-sync ({})…", dev.ov)));
            let t = std::time::Instant::now();
            let eng = engine(&w2l_model, dev).inspect_err(|e| {
                abort.store(true, Ordering::Relaxed);
                on_step(native::Step::Lipsync, native::StepState::Failed(format!("{e:#}")));
            })?;
            crate::log!("lipsync loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.ov);
            on_step(native::Step::Lipsync, native::StepState::Done(format!("Lip-sync ready ({})", dev.ov)));
            if cancelled() {
                return Ok(None);
            }

            on_step(native::Step::Asr, native::StepState::Running(format!("Loading speech recognition ({})…", dev.asr)));
            let t = std::time::Instant::now();
            let asr = load_asr().inspect_err(|e| {
                abort.store(true, Ordering::Relaxed);
                on_step(native::Step::Asr, native::StepState::Failed(format!("{e:#}")));
            })?;
            crate::log!("asr ({}) loaded in {:.1}s ({})", asr.label(), t.elapsed().as_secs_f32(), dev.asr);
            on_step(native::Step::Asr, native::StepState::Done(format!("ASR ready ({}, {})", asr.label(), dev.asr)));
            if cancelled() {
                return Ok(None);
            }

            let llm = if let Some(url) = &explicit_llm_url {
                on_step(native::Step::Llm, native::StepState::Done("Language model ready (HTTP)".into()));
                LlmBackend::Http { url: url.clone(), model: env("LLM_API_MODEL", ""), api_key: env("LLM_API_KEY", "") }
            } else {
                on_step(native::Step::Llm, native::StepState::Running(format!("Loading language model ({})…", dev.llm)));
                let t = std::time::Instant::now();
                let ov_llm = genai::Llm::new(&llm_model, &dev.llm, cache_dir).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Llm, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("llm loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.llm);
                on_step(native::Step::Llm, native::StepState::Done(format!("Language model ready ({})", dev.llm)));
                LlmBackend::Ov(ov_llm)
            };
            Ok(Some((eng, asr, llm)))
        });

        (voice_h.join().unwrap(), ov_h.join().unwrap())
    });

    let voice_opt = voice_res?;
    let Some((eng, asr, llm)) = ov_res? else {
        bail!("startup cancelled");
    };
    let (speaker, has_http_tts) = match voice_opt {
        Some(pair) => pair,
        None => {
            if cancelled() {
                bail!("startup cancelled");
            }
            on_step(native::Step::Voice, native::StepState::Running(format!("Loading voice model ({tts_dev})…")));
            let t = std::time::Instant::now();
            let sp = tts(&tts_model, &tts_dev, None, cache_dir).inspect_err(|e| {
                on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
            })?;
            crate::log!("tts loaded in {:.1}s ({tts_dev})", t.elapsed().as_secs_f32());
            on_step(native::Step::Voice, native::StepState::Done(format!("Voice ready ({tts_dev})")));
            (sp, false)
        }
    };

    let idle_jpeg = av.jpeg(0).to_vec();
    let app = Arc::new(App {
        eng: Mutex::new(eng),
        av,
        idle_jpeg,
        llm: Mutex::new(llm),
        asr: Mutex::new(asr),
        tts: Mutex::new(speaker),
        devices: dev.clone(),
        tts_device: tts_dev,
        zh: zh_voice(has_http_tts),
    });
    crate::log!("models loaded in {:.1}s", t_all.elapsed().as_secs_f32());
    Ok(app)
}

/// The web kiosk page and its WebSocket on `port` (also what phones use over the LAN / Tailscale).
pub async fn serve_app(app: Arc<App>, port: &str) -> Result<()> {
    let sr = if app.eng.lock().unwrap().has_sr() { " + upscaler" } else { "" };
    let device = app.devices.ov.clone();
    let r = Router::new()
        .route("/", get(|| async { Html(include_str!("../static/index.html")) }))
        .route("/avatar.jpg", get(|State(a): State<Arc<App>>| async move { ([("content-type", "image/jpeg")], a.idle_jpeg.clone()) })) // poster until the stream starts
        .route("/ws", get(|ws: WebSocketUpgrade, State(a): State<Arc<App>>| async move { ws.on_upgrade(move |s| session(s, a)) }))
        .with_state(app);
    let l = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
    crate::log!("listening on http://localhost:{port} (lipsync on {device}{sr})");
    axum::serve(l, r).await?;
    Ok(())
}

fn json(v: serde_json::Value) -> Message {
    Message::Text(v.to_string().into())
}

/// Client -> server: {"type":"offer","sdp"} (WebRTC, answered with {"type":"answer","sdp","alpha"}; with alpha the
/// video is the picture stacked over its cut-out mask), {"type":"chat","text","turn"},
/// binary [u16 turn, pcm16 16 kHz mic recording...], or {"type":"stop"}. Any new request also interrupts the reply in progress.
/// Server -> client: {"type":"user"|"bot"|"end"|"error", "turn", ...} and {"type":"speaking","on"} when speech starts/stops
/// showing. Video and audio go over WebRTC as one continuous stream (idle loop between sentences).
/// The client drops text tagged with a turn other than its latest.
async fn session(ws: WebSocket, app: Arc<App>) {
    use futures_util::{SinkExt, StreamExt};
    let (mut sink, stream) = ws.split();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Message>(256);
    let writer = tokio::spawn(async move {
        while let Some(m) = rx.recv().await {
            if sink.send(m).await.is_err() {
                break;
            }
        }
    });
    let incoming = stream.take_while(|m| std::future::ready(m.is_ok())).filter_map(|m| std::future::ready(m.ok()));
    conversation(incoming, tx, app, Arc::new(stream::Player::default())).await; // drops the peer (media loop) and tx
    let _ = writer.await;
}

/// One visitor's conversation, whatever the transport: `incoming` client messages (see `session`), replies on `tx`,
/// speech scheduled on `player`. The web page attaches a WebRTC stream with an offer; the native window plays `player` itself.
pub async fn conversation(incoming: impl futures_util::Stream<Item = Message>, tx: Tx, app: Arc<App>, player: Arc<stream::Player>) {
    use futures_util::StreamExt;
    let mut stream = std::pin::pin!(incoming);
    let history = Arc::new(Mutex::new(vec![serde_json::json!({"role": "system", "content": system_prompt(app.zh, "")})]));
    let mut _peer: Option<stream::Peer> = None; // dropped (closed) with the session
    let mut running: Option<(tokio::task::JoinHandle<()>, Arc<AtomicBool>)> = None;
    while let Some(msg) = stream.next().await {
        let input = match msg {
            Message::Text(t) => {
                let v: serde_json::Value = serde_json::from_str(&t).unwrap_or_default();
                if v["type"] == "offer" {
                    let tx1 = tx.clone();
                    let speaking = move |on: bool| drop(tx1.try_send(json(serde_json::json!({"type": "speaking", "on": on}))));
                    let reply = match serde_json::from_value(v) {
                        Ok(offer) => stream::answer(offer, app.av.clone(), player.clone(), speaking).await.map_err(|e| e.to_string()),
                        Err(e) => Err(e.to_string()),
                    };
                    let _ = tx.send(json(match reply {
                        Ok((peer, local)) => {
                            _peer = Some(peer);
                            serde_json::json!({"type": "answer", "sdp": local.sdp, "alpha": app.av.alpha(0).is_some()})
                        }
                        Err(e) => serde_json::json!({"type": "error", "text": format!("webrtc: {e}")}),
                    })).await;
                    continue;
                }
                match (v["type"].as_str(), v["text"].as_str()) {
                    (Some("chat"), Some(text)) => Some((v["turn"].as_u64().unwrap_or(0) as u16, Input::Text(text.to_owned()))),
                    (Some("stop"), _) => None,
                    _ => continue,
                }
            }
            Message::Binary(b) if b.len() >= 2 => {
                let pcm = b[2..].chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect();
                Some((u16::from_le_bytes([b[0], b[1]]), Input::Audio(pcm)))
            }
            _ => continue,
        };
        if let Some((task, cancel)) = running.take() {
            cancel.store(true, Ordering::Relaxed);
            let _ = task.await; // models are single-user: finish unwinding before the next turn
        }
        player.clear(); // barge-in: back to the idle loop on the next frame
        if let Some((id, input)) = input {
            let cancel = Arc::new(AtomicBool::new(false));
            let task = tokio::spawn(turn_task(app.clone(), history.clone(), tx.clone(), player.clone(), id, input, cancel.clone()));
            running = Some((task, cancel));
        }
    }
    if let Some((task, cancel)) = running {
        cancel.store(true, Ordering::Relaxed);
        let _ = task.await;
    }
    drop(_peer); // stops the media loop, which holds a sender (speaking events): otherwise the session's writer never ends
    drop(tx);
}

enum Input {
    Text(String),
    Audio(Vec<f32>),
}

async fn turn_task(app: Arc<App>, history: Arc<Mutex<Vec<serde_json::Value>>>, tx: Tx, player: Arc<stream::Player>, id: u16, input: Input, cancel: Arc<AtomicBool>) {
    let send = |v: serde_json::Value| {
        let mut v = v;
        v["turn"] = id.into();
        json(v)
    };
    let t0 = std::time::Instant::now();
    let tracer = global::tracer("avatar");
    let cx = Otel::current_with_span(tracer.start("turn"));
    let text = match input {
        Input::Text(t) => Some(t),
        Input::Audio(pcm) => {
            let app_asr = app.clone();
            let span = tracer.start_with_context("asr", &cx);
            let (t, asr_kind) = tokio::task::spawn_blocking(move || {
                let mut g = app_asr.asr.lock().unwrap();
                let kind = g.label();
                (g.transcribe(&pcm).unwrap_or_default(), kind)
            })
            .await
            .unwrap_or_else(|_| (String::new(), "asr"));
            drop(span);
            telemetry::m().asr.record(t0.elapsed().as_secs_f64(), &[]);
            telemetry::busy(&app.devices.asr, asr_kind, t0.elapsed());
            crate::log!("turn {id}: asr ({asr_kind}) {:.2}s", t0.elapsed().as_secs_f32());
            let _ = tx.send(send(serde_json::json!({"type": "user", "text": t}))).await;
            Some(t)
        }
    };
    let Some(text) = text.filter(|t| !t.trim().is_empty() && !cancel.load(Ordering::Relaxed)) else {
        let _ = tx.send(send(serde_json::json!({"type": "end"}))).await;
        return;
    };
    let mut msgs = history.lock().unwrap().clone();
    let prev_user = msgs.iter().rev().find(|m| m["role"] == "user").and_then(|m| m["content"].as_str()).unwrap_or("");
    let query_ctx = if prev_user.is_empty() { text.clone() } else { format!("{prev_user} {text}") };
    if let Some(sys) = msgs.first_mut() {
        *sys = serde_json::json!({"role": "system", "content": system_prompt(app.zh, &query_ctx)});
    }
    msgs.push(serde_json::json!({"role": "user", "content": text}));
    let end = match turn(app, msgs.clone(), tx.clone(), player, id, cancel, t0, cx.clone()).await {
        Ok(reply) => {
            // an interrupted reply is kept as far as it got, so the model knows what it already said
            msgs.push(serde_json::json!({"role": "assistant", "content": reply}));
            if msgs.len() > MAX_HISTORY {
                msgs.drain(1..msgs.len() - MAX_HISTORY + 1); // keep the system prompt
            }
            *history.lock().unwrap() = msgs;
            serde_json::json!({"type": "end"})
        }
        Err(e) => serde_json::json!({"type": "error", "text": e.to_string()}),
    };
    cx.span().end();
    let _ = tx.send(send(end)).await;
}

/// Pop the next complete sentence from `buf`: ending in punctuation followed by whitespace, or in Chinese full-width
/// punctuation followed by anything (no spaces in Chinese); a full-width comma also ends a long enough clause, so the
/// slower voice-clone TTS can start sooner (only when `comma`: the first chunk, since every split adds a pause).
fn next_sentence(buf: &mut String, min_len: usize, comma: bool) -> Option<String> {
    let mut it = buf.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        let end = i + c.len_utf8();
        let next = it.peek().map(|(_, n)| *n);
        let len = buf[..end].trim().chars().count(); // characters, so 12 is about 2.5 s of Chinese speech
        let boundary = match c {
            '.' | '!' | '?' | ';' | '\n' => next.is_some_and(char::is_whitespace),
            '。' | '！' | '？' | '；' => next.is_some_and(|n| !matches!(n, '。' | '！' | '？' | '”' | '」')),
            '，' => comma && next.is_some(),
            _ => false,
        };
        if boundary && len >= min_len {
            let s: String = buf.drain(..end).collect();
            return Some(s.trim().to_string());
        }
    }
    None
}

fn speakable(s: &str) -> String {
    s.replace("<think>", "").replace("</think>", "").replace(['*', '#', '`', '_'], "").trim().to_string()
}

/// LLM streams text -> sentences -> TTS -> lipsync, concurrently. Returns the full reply.
type Tx = tokio::sync::mpsc::Sender<Message>;

/// Returns the reply text; stops early (Ok, partial text) once `cancel` is set.
async fn turn(app: Arc<App>, messages: Vec<serde_json::Value>, tx: Tx, player: Arc<stream::Player>, id: u16, cancel: Arc<AtomicBool>, t0: std::time::Instant, cx: Otel) -> Result<String> {
    let tracer = global::tracer("avatar");
    let (stx, srx) = std::sync::mpsc::channel::<String>();
    let (app1, tx1, cancel1) = (app.clone(), tx.clone(), cancel.clone());
    let mut llm_span = tracer.start_with_context("llm", &cx);
    let llm = tokio::task::spawn_blocking(move || -> Result<String> {
        let (mut full, mut buf, mut first) = (String::new(), String::new(), true);
        let t_llm = std::time::Instant::now();
        app1.llm.lock().unwrap().chat(&serde_json::Value::Array(messages), 256, |piece| {
            full.push_str(piece);
            buf.push_str(piece);
            let ok = tx1.blocking_send(json(serde_json::json!({"type": "bot", "text": piece, "turn": id}))).is_ok();
            while let Some(s) = next_sentence(&mut buf, if first { 6 } else { 12 }, first) {
                first = false;
                if !s.is_empty() && stx.send(s).is_err() {
                    return false;
                }
            }
            ok && !cancel1.load(Ordering::Relaxed)
        })?;
        if !buf.trim().is_empty() && !cancel1.load(Ordering::Relaxed) {
            let _ = stx.send(buf.trim().to_string());
        }
        telemetry::busy(&app1.devices.llm, "llm", t_llm.elapsed());
        llm_span.set_attribute(KeyValue::new("chars", full.chars().count() as i64));
        llm_span.end();
        Ok(speakable(&full))
    });
    // TTS runs one sentence ahead of lip-sync, so the next sentence is synthesised while this one is lip-synced
    let (ptx, prx) = std::sync::mpsc::sync_channel::<(Vec<f32>, u32)>(1);
    let (app2, cancel2, cx2) = (app.clone(), cancel.clone(), cx.clone());
    let tts = tokio::task::spawn_blocking(move || -> Result<()> {
        for (n, sentence) in srx.iter().enumerate() {
            let t_sentence = t0.elapsed().as_secs_f32();
            let text = speakable(&sentence);
            if cancel2.load(Ordering::Relaxed) {
                break;
            }
            if text.is_empty() {
                continue;
            }
            let t_tts = std::time::Instant::now();
            let mut span = global::tracer("avatar").start_with_context("tts", &cx2);
            span.set_attribute(KeyValue::new("text", text.clone()));
            let (pcm, sr) = { app2.tts.lock().unwrap().speak(&text)? };
            span.end();
            telemetry::m().tts_speed.record(pcm.len() as f64 / sr as f64 / t_tts.elapsed().as_secs_f64(), &[]);
            telemetry::busy(&app2.tts_device, "tts", t_tts.elapsed());
            crate::log!(
                "turn {id}: tts {n}: {:.1}s audio in {:.1}s (sentence ready {t_sentence:.2}s)",
                pcm.len() as f32 / sr as f32,
                t_tts.elapsed().as_secs_f32()
            );
            if cancel2.load(Ordering::Relaxed) || ptx.send((pcm, sr)).is_err() {
                break;
            }
        }
        Ok(())
    });
    let speak = tokio::task::spawn_blocking(move || -> Result<()> {
        let tracer = global::tracer("avatar");
        let mut prev_end = None;
        for (n, (pcm, sr)) in prx.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            // schedule the audio on the stream clock first, then lip-sync against the loop frames it will play over
            let seg = player.schedule(resample(&pcm, sr, stream::SR));
            if n == 0 {
                let lead = seg.start.saturating_sub(player.now()) as f32 / FPS as f32;
                telemetry::m().first_audio.record(t0.elapsed().as_secs_f64(), &[]);
                crate::log!("turn {id}: first audio ready {:.2}s, shown in {lead:.2}s", t0.elapsed().as_secs_f32());
            } else if let Some(end) = prev_end {
                // silence between this sentence and the previous one on the stream clock (0 = back to back)
                telemetry::m().gap.record(seg.start.saturating_sub(end) as f64 / FPS as f64, &[]);
                crate::log!("turn {id}: gap before sentence {n}: {:.2}s", seg.start.saturating_sub(end) as f32 / FPS as f32);
            }
            prev_end = Some(seg.start + seg.frames());
            let pcm16 = to_16k(&pcm, sr);
            let tl = std::time::Instant::now();
            let span = tracer.start_with_context("lipsync", &cx);
            let mut eng = app.eng.lock().unwrap();
            let mut ls = Lipsync::new(seg.start as usize);
            let chunks: Vec<_> = pcm16.chunks(CHUNK).collect();
            for (i, c) in chunks.iter().enumerate() {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(());
                }
                ls.mel.push(c);
                for (_, patch) in ls.drain_patches(&mut eng, &app.av, i + 1 == chunks.len())? {
                    seg.push_patch(patch);
                }
            }
            drop(span);
            telemetry::m().lipsync_speed.record(seg.frames() as f64 / FPS as f64 / tl.elapsed().as_secs_f64(), &[]);
            let left = (seg.start + seg.frames()).saturating_sub(player.now()) as f32 / FPS as f32;
            crate::log!(
                "turn {id}: lipsync {n}: {:.1}s video in {:.1}s, done {left:.1}s before its end",
                seg.frames() as f32 / FPS as f32,
                tl.elapsed().as_secs_f32()
            );
        }
        Ok(())
    });
    let reply = llm.await??;
    speak.await??;
    tts.await??;
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn splits_sentences() {
        let mut b = "Hi. Hello there, friend! And more".to_string();
        assert_eq!(next_sentence(&mut b, 5, true).as_deref(), Some("Hi. Hello there, friend!")); // "Hi." too short alone
        assert_eq!(next_sentence(&mut b, 5, true), None); // no boundary yet
        assert_eq!(b, " And more");
        let mut c = "Version 2.5 is out. ".to_string();
        assert_eq!(next_sentence(&mut c, 5, true).as_deref(), Some("Version 2.5 is out."));
        let mut z = String::from("你好呀！我是你的数字助手，今天想聊点什么呢，告诉我吧？好");
        assert_eq!(next_sentence(&mut z, 12, true).as_deref(), Some("你好呀！我是你的数字助手，")); // "你好呀！" too short alone
        assert_eq!(next_sentence(&mut z, 12, false).as_deref(), Some("今天想聊点什么呢，告诉我吧？")); // no comma split after the first chunk
    }

    #[test]
    fn resample_borrows_and_scales() {
        let src = [0.0f32, 1.0, 0.0, -1.0];
        assert_eq!(resample(&src, 16_000, 16_000), src);
        let up = resample(&src, 24_000, 48_000);
        assert_eq!(up.len(), 8);
        assert!((up[1] - 0.5).abs() < 1e-6);
        assert!(to_16k(&[], 48_000).is_empty());
    }

    #[test]
    fn selects_relevant_knowledge_sections() {
        let md = std::fs::read_to_string("assets/knowledge/fanren.md").unwrap();
        let unrelated = select_knowledge(&md, "附近有什么好吃的餐厅推荐吗？");
        assert!(unrelated.contains("银月"), "must keep core identity");
        assert!(unrelated.chars().count() < md.chars().count() / 3, "unrelated query should shrink prompt drastically");
        let self_q = select_knowledge(&md, "请简单介绍一下你自己");
        assert!(self_q.contains("银月狼族") && self_q.contains("青竹蜂云剑"));
        assert!(!self_q.contains("黄龙山之战"), "should omit unrelated war section");
        let war_q = select_knowledge(&md, "慕兰之战讲了什么？");
        assert!(war_q.contains("黄龙山之战"));
    }

    #[test]
    fn parses_openai_sse_and_chunked() {
        assert_eq!(parse_sse_line("data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n").unwrap().as_deref(), Some("你好"));
        assert_eq!(parse_sse_line("data: [DONE]\n").unwrap(), None);
        assert_eq!(parse_sse_line(": keepalive\n").unwrap().as_deref(), Some(""));
        let decoded = decode_chunked(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n").unwrap();
        assert_eq!(decoded, b"hello world");
    }

    #[test]
    fn encodes_and_decodes_wav_roundtrip() {
        let src = vec![0.0f32, 0.5, -0.5, 0.25];
        let wav = encode_wav_16k(&src).unwrap();
        let (decoded, sr) = read_wav(&wav).unwrap();
        assert_eq!(sr, 16_000);
        assert_eq!(decoded.len(), src.len());
        assert!((decoded[1] - 0.5).abs() < 1e-3);
    }
}
