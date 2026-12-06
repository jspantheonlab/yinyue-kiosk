mod genai;
mod lipsync;
mod mel;
mod stream;
mod bundle;
mod native;
mod telemetry;
mod textinput;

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

fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

/// Decode a WAV (any rate/channels, int or float) to mono 16 kHz f32.
fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>> {
    let (mono, sr) = read_wav(bytes)?;
    Ok(to_16k(mono, sr))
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
fn to_16k(mono: Vec<f32>, sr: u32) -> Vec<f32> {
    resample(mono, sr, mel::SR)
}

fn resample(mono: Vec<f32>, sr: u32, to: u32) -> Vec<f32> {
    if sr == to || mono.is_empty() {
        return mono;
    }
    // shortcut: linear resampling; fine for mel features and for 24k->48k playback (an exact 2x); use a sinc resampler for odd ratios
    let ratio = sr as f64 / to as f64;
    let n = (mono.len() as f64 / ratio) as usize;
    (0..n)
        .map(|i| {
            let p = i as f64 * ratio;
            let (j, f) = (p as usize, (p.fract()) as f32);
            mono[j] * (1.0 - f) + mono.get(j + 1).copied().unwrap_or(mono[j]) * f
        })
        .collect()
}

fn jpeg(img: &image::RgbImage) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut buf, 85).encode_image(img)?;
    Ok(buf)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if matches!(args.get(1).map(String::as_str), None | Some("app")) {
        bundle::enter()?; // the desktop app: bundle folder + kiosk.env, before anything reads the environment
    }
    let model = env("W2L_MODEL", "models/wav2lip_gan.xml");
    let device = env("OV_DEVICE", "CPU");
    match args.get(1).map(String::as_str) {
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
        Some("render") if args.len() == 5 => render(&model, &device, &args[2], &args[3], &args[4])?,
        Some("serve") if args.len() >= 3 => {
            let port = args.get(3).map(String::as_str).unwrap_or("8080");
            tokio::runtime::Runtime::new()?.block_on(serve(&model, &device, &args[2], port))?
        }
        // the desktop app (also what a double-click runs): native window + the web page for phones on PORT
        Some("app") | None => {
            env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init(); // gpui reports window / GPU problems here
            let avatar = args.get(2).cloned().unwrap_or_else(|| env("AVATAR", "assets/fox7.json"));
            let _voice = bundle::start_voice()?; // stopped when the app exits
            let _otel = telemetry::init()?;
            let app = load(&model, &device, &avatar)?;
            let rt = tokio::runtime::Runtime::new()?;
            let port = env("PORT", "8090");
            if port != "0" {
                let a = app.clone();
                rt.spawn(async move {
                    if let Err(e) = serve_app(a, &port).await {
                        crate::log!("web page: {e:#}");
                    }
                });
            }
            native::run(app, rt.handle().clone())?;
        }
        _ => bail!("usage: avatar [app [avatar.json]] | mel <in.wav> <out.f32> | render <avatar.json> <in.wav> <out.mp4> | serve <avatar.json> [port]\n env: OV_DEVICE=CPU|GPU|NPU, W2L_MODEL, SR_MODEL (\"\" = off), SR_DEVICE"),
    }
    Ok(())
}

/// Lip-sync engine from env: W2L model on `device`, plus the optional upscaler (SR_MODEL="" disables, SR_DEVICE default GPU).
fn engine(model: &str, device: &str) -> Result<Engine> {
    let (sr, sr_dev) = (env("SR_MODEL", "models/esrgan_x4.xml"), env("SR_DEVICE", "GPU"));
    Engine::new(model, device, (!sr.is_empty()).then_some((sr.as_str(), sr_dev.as_str())))
}

/// Offline check of the streaming path: wav -> chunks -> frames -> ffmpeg mp4.
fn render(model: &str, device: &str, avatar: &str, wav: &str, out: &str) -> Result<()> {
    let av = Avatar::load(avatar)?;
    let mut eng = engine(model, device)?;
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
    println!("{n} frames for {:.1}s audio in {secs:.2}s ({:.1} fps) on {device}{}", pcm.len() as f32 / mel::SR as f32, n as f32 / secs, if eng.has_sr() { " + upscaler" } else { "" });
    Ok(())
}


const SYSTEM: &str = "You are Yinyue (銀月), a friendly digital receptionist on a kiosk screen. \
Your replies are spoken aloud, so answer in one to three short conversational sentences. \
No lists, no markdown, no emoji. Always reply in the language the visitor speaks. \
You have no access to maps, the internet or local information: never invent addresses, prices or facts, say you are not sure instead.";
/// SYSTEM for a Mandarin kiosk (TTS_LANG=chinese): a small LLM follows a Chinese prompt much better for Chinese replies.
const SYSTEM_ZH: &str = "你是銀月，一位在自助服务屏幕上的亲切数字接待员。你的回答会被朗读出来，所以请用一到三句简短口语化的简体中文回答。\
不要使用列表、Markdown、表情符号或英文单词。你无法使用地图、互联网或本地信息：绝不要编造地址、店名、价格或事实，不确定时请直接说不确定。";
/// The system prompt plus the knowledge pack (KNOWLEDGE, default assets/knowledge/fanren.md; "" = none), read per session
/// so an edited pack applies to the next visitor without a restart.
fn system_prompt() -> String {
    let base = if zh_voice() { SYSTEM_ZH } else { SYSTEM };
    match std::fs::read_to_string(env("KNOWLEDGE", "assets/knowledge/fanren.md")) {
        Ok(k) if !k.trim().is_empty() => format!(
            "{base}\n\n{}\n\n{}",
            if zh_voice() { "关于你自己和《凡人修仙传》的问题，请依据下面的资料回答，资料里没有的就说不确定：" } else { "For questions about yourself and the story you come from, answer from these notes, and say you are not sure if they do not cover it:" },
            k.trim()
        ),
        _ => base.to_string(),
    }
}
const MAX_HISTORY: usize = 12; // messages kept per session, bounds prompt size and memory

pub struct App {
    eng: Mutex<Engine>, // lip-sync; sessions take turns (kiosk = one user)
    av: Arc<Avatar>,
    idle_jpeg: Vec<u8>,
    llm: Mutex<genai::Llm>,
    asr: Mutex<genai::Whisper>,
    tts: Mutex<Speaker>,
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
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").context("TTS_URL must start with http://")?;
    let (host, path) = rest.split_once('/').map_or((rest, "/".to_string()), |(h, p)| (h, format!("/{p}")));
    let mut s = std::net::TcpStream::connect(host).with_context(|| format!("TTS service at {url}"))?;
    write!(s, "POST {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    let mut resp = Vec::new();
    s.read_to_end(&mut resp)?;
    let split = resp.windows(4).position(|w| w == b"\r\n\r\n").context("bad HTTP response")?;
    let head = String::from_utf8_lossy(&resp[..split]);
    anyhow::ensure!(head.starts_with("HTTP/1.1 200"), "TTS service: {}", String::from_utf8_lossy(&resp[..resp.len().min(300)]));
    anyhow::ensure!(!head.to_ascii_lowercase().contains("transfer-encoding: chunked"), "TTS service sent a chunked response");
    Ok(resp[split + 4..].to_vec())
}

/// Mandarin voice: TTS_LANG=chinese, the default with TTS_URL.
fn zh_voice() -> bool {
    env("TTS_LANG", if env("TTS_URL", "").is_empty() { "" } else { "chinese" }) == "chinese"
}

/// TTS_URL set: GPT-SoVITS service cloning VOICE (default assets/voice/ref.wav, transcript in ref.txt, TTS_LANG zh).
/// Otherwise Kokoro with a stock voice (VOICE=voices/*.bin), or a Qwen3-TTS Base folder cloning VOICE=<ref.wav>
/// (24 kHz mono, transcript in <ref.txt> next to it; TTS_LANG e.g. chinese, default auto-detect).
fn tts(dir: &str, device: &str) -> Result<Speaker> {
    let wav = env("VOICE", "assets/voice/ref.wav");
    let transcript = || std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt")).with_context(|| format!("transcript for {wav}"));
    let url = env("TTS_URL", "");
    if !url.is_empty() {
        let lang = if zh_voice() { "zh" } else { "auto" };
        let req = serde_json::json!({"text_lang": lang, "ref_audio_path": std::fs::canonicalize(&wav)?.to_string_lossy().trim_start_matches(r"\\?\"), "prompt_text": transcript()?.trim(),
            "prompt_lang": "zh", "text_split_method": "cut0", "parallel_infer": false, "media_type": "wav"});
        let mut sp = Speaker::Http { url, req };
        sp.speak("你好。").context("TTS service warm-up")?; // also caches the reference on the service
        return Ok(sp);
    }
    let engine = genai::Tts::new(dir, device)?;
    if !std::path::Path::new(dir).join("openvino_talker_model.xml").exists() {
        return Ok(Speaker::Ov(engine, genai::Voice::Kokoro(genai::load_voice(&env("VOICE", &format!("{dir}/voices/af_heart.bin")))?)));
    }
    let (pcm, sr) = read_wav(&std::fs::read(&wav)?)?;
    let pcm = resample(pcm, sr, 24000);
    let voice = genai::CloneVoice::new(&engine, &pcm, transcript()?.trim(), &env("TTS_LANG", ""))?;
    Ok(Speaker::Ov(engine, genai::Voice::Clone(voice)))
}

async fn serve(model: &str, device: &str, avatar: &str, port: &str) -> Result<()> {
    let _otel = telemetry::init()?;
    serve_app(load(model, device, avatar)?, port).await
}

/// Load the avatar and every model (shared by the web server and the native window).
pub fn load(model: &str, device: &str, avatar: &str) -> Result<Arc<App>> {
    let av = Avatar::load(avatar)?;
    let t = std::time::Instant::now();
    av.canvas(0); // decode every loop frame now, not when the first visitor connects
    crate::log!("avatar: {} {:?} stream frames decoded in {:.1}s", avatar, av.canvas_size(), t.elapsed().as_secs_f32());
    let m = |k: &str, d: &str| env(k, d);
    let t = std::time::Instant::now();
    let app = Arc::new(App {
        eng: Mutex::new(engine(model, device)?),
        idle_jpeg: av.jpeg(0).to_vec(),
        av: Arc::new(av),
        llm: Mutex::new(genai::Llm::new(&m("LLM_MODEL", "models/Qwen3-1.7B-int4-ov"), &m("LLM_DEVICE", "CPU"))?),
        asr: Mutex::new(genai::Whisper::new(&m("ASR_MODEL", "models/whisper-small-int8-ov"), &m("ASR_DEVICE", "CPU"))?),
        tts: Mutex::new(tts(&m("TTS_MODEL", "models/Kokoro-82M-int8-ov"), &m("TTS_DEVICE", "CPU"))?),
    });
    println!("models loaded in {:.1}s", t.elapsed().as_secs_f32());
    Ok(app)
}

/// The web kiosk page and its WebSocket on `port` (also what phones use over the LAN / Tailscale).
pub async fn serve_app(app: Arc<App>, port: &str) -> Result<()> {
    let sr = if app.eng.lock().unwrap().has_sr() { " + upscaler" } else { "" };
    let device = env("OV_DEVICE", "CPU");
    let r = Router::new()
        .route("/", get(|| async { Html(include_str!("../static/index.html")) }))
        .route("/avatar.jpg", get(|State(a): State<Arc<App>>| async move { ([("content-type", "image/jpeg")], a.idle_jpeg.clone()) })) // poster until the stream starts
        .route("/ws", get(|ws: WebSocketUpgrade, State(a): State<Arc<App>>| async move { ws.on_upgrade(move |s| session(s, a)) }))
        .with_state(app);
    let l = tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;
    println!("listening on http://localhost:{port} (lipsync on {device}{sr})");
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
    let history = Arc::new(Mutex::new(vec![serde_json::json!({"role": "system", "content": system_prompt()})]));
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
            let app = app.clone();
            let span = tracer.start_with_context("asr", &cx);
            let heard = tokio::task::spawn_blocking(move || app.asr.lock().unwrap().transcribe(&pcm)).await;
            drop(span);
            let t = heard.ok().and_then(Result::ok).unwrap_or_default();
            telemetry::m().asr.record(t0.elapsed().as_secs_f64(), &[]);
            telemetry::busy(&env("ASR_DEVICE", "CPU"), "whisper", t0.elapsed());
            crate::log!("turn {id}: asr {:.2}s", t0.elapsed().as_secs_f32());
            let _ = tx.send(send(serde_json::json!({"type": "user", "text": t}))).await;
            Some(t)
        }
    };
    let Some(text) = text.filter(|t| !t.trim().is_empty() && !cancel.load(Ordering::Relaxed)) else {
        let _ = tx.send(send(serde_json::json!({"type": "end"}))).await;
        return;
    };
    let mut msgs = history.lock().unwrap().clone();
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
            while let Some(s) = next_sentence(&mut buf, 12, first) {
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
        telemetry::busy(&env("LLM_DEVICE", "CPU"), "llm", t_llm.elapsed());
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
            let (pcm, sr) = {
                app2.tts.lock().unwrap().speak(&text)?
            };
            span.end();
            telemetry::m().tts_speed.record(pcm.len() as f64 / sr as f64 / t_tts.elapsed().as_secs_f64(), &[]);
            telemetry::busy(&env("TTS_DEVICE", "CPU"), "tts", t_tts.elapsed());
            crate::log!("turn {id}: tts {n}: {:.1}s audio in {:.1}s (sentence ready {t_sentence:.2}s)", pcm.len() as f32 / sr as f32, t_tts.elapsed().as_secs_f32());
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
            let seg = player.schedule(resample(pcm.clone(), sr, stream::SR));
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
            let pcm16 = to_16k(pcm, sr);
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
                for (idx, f) in ls.drain(&mut eng, &app.av, i + 1 == chunks.len())? {
                    seg.push(&f, app.av.box_at(seg.start as usize + idx));
                }
            }
            drop(span);
            telemetry::m().lipsync_speed.record(seg.frames() as f64 / FPS as f64 / tl.elapsed().as_secs_f64(), &[]);
            let left = (seg.start + seg.frames()).saturating_sub(player.now()) as f32 / FPS as f32;
            crate::log!("turn {id}: lipsync {n}: {:.1}s video in {:.1}s, done {left:.1}s before its end", seg.frames() as f32 / FPS as f32, tl.elapsed().as_secs_f32());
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
}
