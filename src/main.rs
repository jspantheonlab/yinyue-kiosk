#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

#[cfg(not(target_os = "ios"))]
mod asr;
mod bundle;
#[cfg(not(target_os = "ios"))]
mod genai;
mod ios_models;
mod lipsync;
mod mel;
#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
mod metal;
#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
mod metal_asr;
#[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
#[cfg_attr(not(target_os = "ios"), allow(dead_code))]
mod metal_lipsync;
mod native;
#[cfg(not(target_os = "ios"))]
mod ov;
mod prereq;
mod stream;
mod telemetry;
mod vad;

use anyhow::{bail, Context, Result};
#[cfg(not(target_os = "ios"))]
use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::State,
    response::Html,
    routing::get,
    Router,
};
use lipsync::{Avatar, Engine, Lipsync, FPS};
#[cfg(not(target_os = "ios"))]
use opentelemetry::trace::{Span, TraceContextExt, Tracer};
#[cfg(not(target_os = "ios"))]
use opentelemetry::{global, Context as Otel, KeyValue};
#[cfg(not(target_os = "ios"))]
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Transport-neutral chat message shared between the web kiosk WebSocket and the native Rune UI
/// (desktop and standalone iOS, with zero `axum` dependency on iOS).
pub(crate) enum ChatMsg {
    Text(String),
    Binary(Vec<u8>),
}

const CHUNK: usize = mel::SR as usize / 10; // feed audio in 100 ms pieces, like a streaming TTS would

#[cfg(not(target_os = "ios"))]
pub(crate) fn default_tts_model() -> String {
    if let Ok(v) = std::env::var("TTS_MODEL") {
        if !v.trim().is_empty() {
            return v;
        }
    }
    if std::path::Path::new("models/Qwen3-TTS-0.6B-Base-ov/openvino_talker_model.xml").is_file() {
        "models/Qwen3-TTS-0.6B-Base-ov".into()
    } else {
        "models/Kokoro-82M-int8-ov".into()
    }
}

pub(crate) fn env(k: &str, d: &str) -> String {
    std::env::var(k).unwrap_or_else(|_| d.into())
}

/// Decode a WAV (any rate/channels, int or float) to mono 16 kHz f32.
#[cfg(not(target_os = "ios"))]
fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>> {
    let (mono, sr) = read_wav(bytes)?;
    Ok(to_16k(&mono, sr))
}

/// WAV bytes -> (mono f32, sample rate).
#[allow(dead_code)]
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

/// Trim leading/trailing silence and shorten long mid-sentence pauses (>200 ms) in TTS output.
pub(crate) fn trim_silence(pcm: Vec<f32>, sr: u32) -> Vec<f32> {
    let w = (sr / 100).max(1) as usize; // 10 ms windows
    let loud: Vec<bool> = pcm.chunks(w).map(|c| c.iter().any(|x| x.abs() > 0.02)).collect();
    let (Some(first), Some(last)) = (loud.iter().position(|&l| l), loud.iter().rposition(|&l| l)) else {
        return pcm;
    };
    let (edge, max_gap) = (3, 20); // windows
    let mut out = Vec::with_capacity(pcm.len());
    let mut quiet = 0; // quiet windows in a row so far
    for (i, c) in pcm.chunks(w).enumerate().take(last + edge + 1).skip(first.saturating_sub(edge)) {
        quiet = if loud[i] { 0 } else { quiet + 1 };
        let ahead = loud[i..].iter().position(|&l| l).unwrap_or(usize::MAX);
        if loud[i] || i < first || i > last || quiet <= max_gap / 2 || ahead <= max_gap / 2 {
            out.extend_from_slice(c);
        }
    }
    out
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

#[cfg(target_os = "ios")]
fn main() -> Result<()> {
    bundle::enter()?;
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let _otel = telemetry::init()?;
    let avatar = env("AVATAR", "assets/fox9.json");
    let rt = tokio::runtime::Runtime::new()?;
    let web_started = Arc::new(AtomicBool::new(false));
    native::run(avatar, web_started, rt.handle().clone(), move |report, av_path, existing_av, loader, _rt| {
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
        match load_models(av, &report.devices, None, &|s, st| loader.step(s, st), &|| loader.is_stopped()) {
            Ok(app) => {
                if !loader.is_stopped() {
                    loader.ready(app);
                }
            }
            Err(e) => {
                if !loader.is_stopped() {
                    let msg = format!("{e:#}");
                    crate::log!("ios startup failed: {msg}");
                    loader.failed(msg);
                }
            }
        }
    })?;
    Ok(())
}

#[cfg(not(target_os = "ios"))]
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
            let avatar = args.get(2).cloned().unwrap_or_else(|| env("AVATAR", "assets/fox9.json"));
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
        // the desktop app (also what a double-click runs): opens immediately on the Preflight Check screen,
        // runs hardware/model/connection checks live, then loads models in parallel before entering the avatar screen
        Some("app") | None => {
            env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init(); // UI/GPU logs go here
            let _otel = telemetry::init()?;
            let avatar = args.get(2).cloned().unwrap_or_else(|| env("AVATAR", "assets/fox9.json"));
            let rt = tokio::runtime::Runtime::new()?;
            let port = env("PORT", "8090");
            let web_started = Arc::new(AtomicBool::new(false));
            let web_flag = web_started.clone();
            native::run(avatar, web_started, rt.handle().clone(), move |report, av_path, existing_av, loader, rt| {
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
                match load_models(av, &report.devices, None, &|s, st| loader.step(s, st), &|| loader.is_stopped()) {
                    Ok(app) => {
                        if loader.is_stopped() {
                            return;
                        }
                        if port != "0" && !web_flag.swap(true, Ordering::SeqCst) {
                            let (a, p) = (app.clone(), port.clone());
                            let wf = web_flag.clone();
                            rt.spawn(async move {
                                if let Err(e) = serve_app(a, &p).await {
                                    wf.store(false, Ordering::SeqCst);
                                    crate::log!("web page (port {p}): {e:#}");
                                }
                            });
                        }
                        loader.ready(app);
                    }
                    Err(e) => {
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
#[cfg(not(target_os = "ios"))]
fn engine(model: &str, dev: &prereq::Devices) -> Result<Engine> {
    let sr = dev.sr.as_ref().map(|(m, d)| (m.as_str(), d.as_str()));
    Engine::new(model, &dev.ov, sr, dev.cache_dir.as_deref())
}

/// Offline check of the streaming path: wav -> chunks -> frames -> ffmpeg mp4.
#[cfg(not(target_os = "ios"))]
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

/// Normalize common Traditional Chinese characters to Simplified so queries like "銀月" or "虛天殿" match `fanren.md`.
fn normalize_zh(s: &str) -> String {
    const PAIRS: &str = "萬万與与專专兩两喪丧豐丰臨临麗丽舉举義义樂乐習习書书亂乱爭争於于雲云僅仅從从們们優优傳传傷伤倫伦偽伪體体俠侠侶侣傾倾備备復复複复奪夺婦妇嬰婴寶宝實实尋寻壽寿盡尽儘尽層层屬属屢屡歲岁島岛巔巅師师帶带廣广莊庄應应異异歸归彎弯強强禦御憶忆懷怀態态戀恋惡恶驚惊慘惨戲戏戰战揚扬護护報报擔担損损撿捡據据搶抢攝摄敵敌數数斬斩斷断無无舊旧時时顯显晉晋曉晓術术機机殺杀雜杂來来楊杨極极楓枫棲栖樣样樁桩夢梦歡欢殘残毀毁氣气沒没渾浑濃浓淵渊溫温滅灭靈灵煉炼煙烟燄焰愛爱牽牵獨独獵猎貓猫環环現现瓏珑瑤瑶電电畫画盤盘眾众禮礼禍祸離离種种積积稱称穩稳築筑級级約约紅红純纯線线終终絆绊經经結结給给絕绝統统續续維维綠绿緣缘縫缝網网羅罗羈羁聯联聰聪膚肤勝胜脈脉脫脱節节薦荐蕩荡藥药獲获藍蓝蘊蕴虛虚蟲虫雖虽蠻蛮蟄蛰蟬蝉見见規规視视覺觉覬觊覦觎認认讓让記记講讲許许訣诀識识訴诉語语說说話话請请諾诺誰谁調调謀谋諧谐謹谨質质費费資资贈赠趕赶趨趋蹤踪軀躯軋轧軌轨轉转輪轮輕轻載载輔辅輩辈邊边遼辽達达過过還还這这進进遠远連连跡迹遺遗釋释裏里裡里銀银鋪铺鋒锋錯错鐧锏鍵键鎮镇鏡镜長长門门閉闭問问闖闯間间聞闻闊阔闕阙陽阳陰阴陣阵階阶陸陆陳陈險险隨随隱隐難难霧雾韌韧韓韩頂顶順顺須须鬚须頗颇頸颈顏颜題题風风飛飞飾饰馳驰駭骇黃黄齊齐龍龙麼么為为係系繫系個个會会點点對对關关發发髮发變变處处後后歷历厲厉開开製制劃划衝冲沖冲準准遊游隻只幹干臺台劇剧國国蘭兰墜坠塢坞劍剑鳳凤獸兽鬥斗嗎吗昇升動动觀观學学";
    s.chars()
        .map(|c| {
            let mut it = PAIRS.chars();
            while let (Some(t), Some(simp)) = (it.next(), it.next()) {
                if c == t {
                    return simp;
                }
            }
            c
        })
        .collect()
}

/// Map common English Fanren terms to Simplified Chinese keywords so English queries pull the right sections.
fn english_query_hints(q_lower: &str) -> String {
    const HINTS: &[(&str, &str)] = &[
        ("yinyue", "银月"),
        ("linglong", "银月 玲珑 昆吾山"),
        ("silver moon", "银月"),
        ("fox", "银月 狐耳 四瞳灵狐"),
        ("wolf", "银月 银月狼族"),
        ("han li", "韩立"),
        ("green bottle", "掌天瓶 小绿瓶"),
        ("bottle", "掌天瓶 小绿瓶"),
        ("bamboo", "青竹蜂云剑"),
        ("sword", "青竹蜂云剑 青元剑诀"),
        ("cauldron", "虚天鼎 虚天殿"),
        ("wings", "风雷翅"),
        ("treasure", "法宝 通天灵宝"),
        ("artifact", "法宝 通天灵宝"),
        ("beetle", "噬金虫"),
        ("bug", "噬金虫 六翼霜蚣"),
        ("insect", "噬金虫 六翼霜蚣"),
        ("pet", "灵虫灵兽 噬金虫 啼魂兽"),
        ("puppet", "傀儡术 大衍神君"),
        ("technique", "功法 秘术 大衍诀 青元剑诀"),
        ("cultivation", "修炼境界 灵根"),
        ("realm", "修炼境界 炼气 筑基 结丹 元婴 化神"),
        ("stage", "修炼境界"),
        ("level", "修炼境界"),
        ("spirit root", "灵根 伪灵根"),
        ("nangong", "南宫婉"),
        ("ziling", "紫灵 汪凝"),
        ("yuanyao", "元瑶 啼魂兽"),
        ("mo caihuan", "墨彩环"),
        ("li feiyu", "厉飞雨"),
        ("doctor mo", "墨居仁 墨大夫"),
        ("donghua", "动画 慕兰之战"),
        ("anime", "动画 慕兰之战"),
        ("novel", "原著小说 忘语 凡人修仙传"),
        ("author", "忘语 原著小说"),
        ("drama", "真人剧 杨洋"),
        ("mulan", "慕兰之战 黄龙山"),
        ("star sea", "乱星海 虚天殿"),
        ("heavenly south", "天南 越国七派 魔道六宗"),
        ("great jin", "大晋 昆吾山"),
        ("kunwu", "昆吾山 镇魔塔 元刹圣祖"),
        ("spirit world", "飞升灵界 灵界"),
        ("seven mysteries", "七玄门 墨大夫"),
        ("yellow maple", "黄枫谷 越国七派"),
        ("bloody forbidden", "血色禁地 南宫婉"),
        ("fallen devil", "坠魔谷"),
        ("meme", "名梗 韩跑跑 厉飞雨"),
    ];
    let mut extra = String::new();
    for (en, zh) in HINTS {
        if q_lower.contains(en) {
            if !extra.is_empty() {
                extra.push(' ');
            }
            extra.push_str(zh);
        }
    }
    extra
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
    if env("KNOWLEDGE_FULL", "") == "1" || trimmed.chars().count() <= 400 {
        return trimmed.to_string();
    }
    let mut sections: Vec<(&str, &str)> = Vec::new(); // (heading, full_section)
    let first = if trimmed.starts_with("## ") {
        Some(0)
    } else {
        trimmed.find("\n## ").map(|p| p + 1)
    };
    if let Some(start) = first {
        let mut rest = &trimmed[start..];
        while !rest.is_empty() {
            let next = rest
                .get(3..)
                .and_then(|r| r.find("\n## "))
                .map(|n| n + 3)
                .unwrap_or(rest.len());
            let sec = rest[..next].trim();
            let heading = sec.lines().next().unwrap_or("");
            sections.push((heading, sec));
            rest = rest[next..].trim_start_matches('\n');
        }
    }
    if sections.is_empty() {
        return trimmed.to_string();
    }
    let self_idx = sections.iter().position(|(h, _)| h.contains("银月"));
    if query.trim().is_empty() {
        return self_idx
            .map(|i| sections[i].1.to_string())
            .unwrap_or_else(|| sections[0].1.to_string());
    }

    let norm = normalize_zh(query);
    let q_lower = norm.to_ascii_lowercase();
    let hints = english_query_hints(&q_lower);
    let search_text = if hints.is_empty() { norm } else { format!("{norm} {hints}") };
    let terms = query_terms(&search_text);
    let asks_self = [
        "你自己", "自我介绍", "你是谁", "叫什么", "本名", "身份", "银月", "玲珑", "狐", "狼", "器灵",
        "你和", "和你", "who are you", "yourself", "yinyue", "linglong",
    ]
    .iter()
    .any(|k| q_lower.contains(k));

    let meta: Vec<(String, String, String)> = sections
        .iter()
        .map(|(heading, body)| {
            let h_low = heading.to_ascii_lowercase();
            let b_low = body.to_ascii_lowercase();
            let labels = body
                .lines()
                .filter_map(|l| {
                    let t = l.trim_start().strip_prefix("- ")?;
                    let end = t.find('：').or_else(|| t.find(':')).unwrap_or(t.len());
                    Some(t[..end].to_ascii_lowercase())
                })
                .collect::<Vec<_>>()
                .join(" ");
            (h_low, labels, b_low)
        })
        .collect();

    // Inverse-document-frequency term weights so ubiquitous names (e.g. "韩立") do not drown out specific topics.
    let term_weights: Vec<(&str, usize, usize)> = terms
        .iter()
        .filter_map(|t| {
            let df = meta.iter().filter(|(_, _, b)| b.contains(t.as_str())).count();
            if df == 0 {
                return None;
            }
            let w = match df {
                1 => 5,
                2 => 4,
                3..=4 => 3,
                5..=7 => 2,
                _ => 1,
            };
            Some((t.as_str(), df, w))
        })
        .collect();

    let mut scored: Vec<(usize, usize)> = sections
        .iter()
        .enumerate()
        .map(|(i, (heading, _))| {
            let (h_low, labels, b_low) = &meta[i];
            let mut score = 0usize;
            for &(t, df, w) in &term_weights {
                if h_low.contains(t) {
                    score += if df > 7 { 3 } else { w * 3 };
                } else if labels.contains(t) {
                    score += if df > 7 { 2 } else { w * 3 };
                } else if b_low.contains(t) {
                    score += w;
                }
            }
            if asks_self {
                if heading.contains("我自己") {
                    score += 10;
                } else if heading.contains("银月") {
                    score += 4;
                }
            }
            (i, score)
        })
        .filter(|(_, s)| *s > 0)
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let chosen: Vec<usize> = scored.into_iter().take(2).map(|(i, _)| i).collect();

    let mut out = Vec::new();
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
    #[allow(dead_code)]
    idle_jpeg: Vec<u8>,
    llm: Mutex<LlmBackend>,
    asr: Mutex<AsrBackend>,
    tts: Mutex<Speaker>,
    devices: prereq::Devices,
    tts_device: String,
    zh: bool,
}

enum LlmBackend {
    #[cfg(not(target_os = "ios"))]
    Ov(genai::Llm),
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
    Metal(metal::MetalLlm),
    #[cfg(not(target_os = "ios"))]
    Http { url: String, model: String, api_key: String },
}

impl LlmBackend {
    fn chat(&mut self, messages: &serde_json::Value, max_new_tokens: usize, on_text: impl FnMut(&str) -> bool) -> Result<()> {
        match self {
            #[cfg(not(target_os = "ios"))]
            LlmBackend::Ov(llm) => llm.chat(messages, max_new_tokens, on_text),
            #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
            LlmBackend::Metal(llm) => llm.chat(messages, max_new_tokens, on_text),
            #[cfg(not(target_os = "ios"))]
            LlmBackend::Http { url, model, api_key } => http_chat_stream(url, model, api_key, messages, max_new_tokens, on_text),
        }
    }
}

enum AsrBackend {
    #[cfg(not(target_os = "ios"))]
    SenseVoice(asr::SenseVoice),
    #[cfg(not(target_os = "ios"))]
    Whisper(genai::Whisper),
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
    #[cfg_attr(not(target_os = "ios"), allow(dead_code))]
    Metal(metal_asr::MetalAsr),
    #[cfg(not(target_os = "ios"))]
    Http(String),
}

impl AsrBackend {
    fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        match self {
            #[cfg(not(target_os = "ios"))]
            AsrBackend::SenseVoice(sv) => sv.transcribe(pcm),
            #[cfg(not(target_os = "ios"))]
            AsrBackend::Whisper(w) => w.transcribe(pcm),
            #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
            AsrBackend::Metal(w) => w.transcribe(pcm),
            #[cfg(not(target_os = "ios"))]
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
            #[cfg(not(target_os = "ios"))]
            AsrBackend::SenseVoice(_) => "sensevoice",
            #[cfg(not(target_os = "ios"))]
            AsrBackend::Whisper(_) => "whisper",
            #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
            AsrBackend::Metal(_) => "whisper-metal",
            #[cfg(not(target_os = "ios"))]
            AsrBackend::Http(_) => "http-asr",
        }
    }
}

#[cfg(not(target_os = "ios"))]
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

/// Text-to-speech: OpenVINO in-process, Apple Silicon Candle Metal in-process, or an optional external HTTP TTS service (`TTS_URL`).
enum Speaker {
    #[cfg(not(target_os = "ios"))]
    Ov(genai::Tts, genai::Voice),
    #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
    Metal(metal::MetalTts),
    #[cfg(not(target_os = "ios"))]
    Http { url: String, req: serde_json::Value },
}

impl Speaker {
    fn speak(&mut self, text: &str) -> Result<(Vec<f32>, u32)> {
        match self {
            #[cfg(not(target_os = "ios"))]
            Speaker::Ov(tts, voice) => tts.speak(text, voice),
            #[cfg(any(all(target_os = "macos", target_arch = "aarch64"), target_os = "ios"))]
            Speaker::Metal(tts) => tts.speak(text),
            #[cfg(not(target_os = "ios"))]
            Speaker::Http { url, req } => {
                req["text"] = text.into();
                let (pcm, sr) = read_wav(&http_post(url, &req.to_string())?)?;
                Ok((trim_silence(pcm, sr), sr))
            }
        }
    }
}

/// Minimal blocking HTTP/1.1 POST of JSON to a local service (`http://host:port/path`); returns the body.
#[cfg(not(target_os = "ios"))]
fn http_post(url: &str, body: &str) -> Result<Vec<u8>> {
    http_post_bytes(url, "application/json", body.as_bytes())
}

#[cfg(not(target_os = "ios"))]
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

#[cfg(not(target_os = "ios"))]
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

#[cfg(not(target_os = "ios"))]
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
#[cfg(not(target_os = "ios"))]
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

/// Streaming OpenAI-compatible `/v1/chat/completions` client (works with `llama-server`, `ollama`, `vllm`, etc.).
#[cfg(not(target_os = "ios"))]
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

/// Mandarin voice: TTS_LANG=chinese, the default for voice-cloning backends (Metal Qwen3-TTS, OpenVINO Qwen3-TTS, or HTTP TTS).
fn zh_voice(default_zh: bool) -> bool {
    env("TTS_LANG", if default_zh { "chinese" } else { "" }) == "chinese"
}

/// `tts_url` set: external HTTP TTS service cloning VOICE. Otherwise OpenVINO Kokoro or Qwen3-TTS Base voice clone.
#[cfg(not(target_os = "ios"))]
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
        sp.speak("你好。").context("TTS service warm-up")?;
        return Ok(sp);
    }
    let engine = genai::Tts::new(dir, device, cache_dir)?;
    if !std::path::Path::new(dir).join("openvino_talker_model.xml").exists() {
        return Ok(Speaker::Ov(engine, genai::Voice::Kokoro(genai::load_voice(&env("VOICE", &format!("{dir}/voices/af_heart.bin")))?)));
    }
    let (pcm, sr) = read_wav(&std::fs::read(&wav)?)?;
    let pcm = resample(&pcm, sr, 24000);
    let lang = env("TTS_LANG", "chinese");
    let voice = genai::CloneVoice::new(&engine, &pcm, transcript()?.trim(), &lang)?;
    Ok(Speaker::Ov(engine, genai::Voice::Clone(voice)))
}

#[cfg(not(target_os = "ios"))]
async fn serve(avatar: &str, port: &str) -> Result<()> {
    let _otel = telemetry::init()?;
    let report = prereq::run(avatar);
    report.print();
    let av = Arc::new(Avatar::load(avatar)?);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_cb = stop.clone();
    let mut load = tokio::task::spawn_blocking(move || load_models(av, &report.devices, None, &|_, _| {}, &|| stop_cb.load(Ordering::SeqCst)));
    let app = tokio::select! {
        loaded = &mut load => loaded??,
        _ = shutdown_signal() => {
            stop.store(true, Ordering::SeqCst);
            drop(_otel);
            std::process::exit(0);
        }
    };
    tokio::select! {
        r = serve_app(app, port) => r,
        _ = shutdown_signal() => Ok(()),
    }
}

/// Load every model in-process on standalone iOS (100% pure-Rust Candle Metal GPU, zero OpenVINO / Python).
/// Loads models sequentially to keep peak initialization RAM well inside iOS 8 GB jetsam limits.
#[cfg(target_os = "ios")]
pub fn load_models(
    av: Arc<Avatar>,
    dev: &prereq::Devices,
    _tts_url: Option<String>,
    on_step: &(impl Fn(native::Step, native::StepState) + Sync),
    stopped: &(impl Fn() -> bool + Sync),
) -> Result<Arc<App>> {
    let t_all = std::time::Instant::now();
    let resolve_str = |k: &str, default: &str| -> String {
        bundle::resolve_model_path(&env(k, default)).to_string_lossy().into_owned()
    };

    on_step(native::Step::Lipsync, native::StepState::Running("Loading Wav2Lip (Metal)…".into()));
    let t = std::time::Instant::now();
    let w2l_path = resolve_str("METAL_W2L_MODEL", metal_lipsync::DEFAULT_W2L_SAFETENSORS);
    let eng = Engine::new(&w2l_path, &dev.ov, None, None).inspect_err(|e| {
        on_step(native::Step::Lipsync, native::StepState::Failed(format!("{e:#}")));
    })?;
    let w2l_dev = eng.device_name();
    crate::log!("ios lipsync loaded in {:.1}s ({w2l_dev})", t.elapsed().as_secs_f32());
    on_step(native::Step::Lipsync, native::StepState::Done(format!("Lip-sync ready ({w2l_dev})")));
    if stopped() {
        bail!("startup cancelled");
    }

    on_step(native::Step::Asr, native::StepState::Running("Loading Whisper ASR (Metal)…".into()));
    let t = std::time::Instant::now();
    let asr_dir = resolve_str("METAL_ASR_MODEL", metal_asr::DEFAULT_WHISPER_DIR);
    let asr = AsrBackend::Metal(metal_asr::MetalAsr::new(&asr_dir).inspect_err(|e| {
        on_step(native::Step::Asr, native::StepState::Failed(format!("{e:#}")));
    })?);
    crate::log!("ios asr loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.asr);
    on_step(native::Step::Asr, native::StepState::Done(format!("Whisper ready ({})", dev.asr)));
    if stopped() {
        bail!("startup cancelled");
    }

    on_step(native::Step::Llm, native::StepState::Running("Loading Qwen3-1.7B LLM (Metal)…".into()));
    let t = std::time::Instant::now();
    let gguf = resolve_str("METAL_LLM_MODEL", metal::DEFAULT_LLM_GGUF);
    let tok = resolve_str("METAL_LLM_TOKENIZER", metal::DEFAULT_LLM_TOKENIZER);
    let llm = LlmBackend::Metal(metal::MetalLlm::new(&gguf, &tok).inspect_err(|e| {
        on_step(native::Step::Llm, native::StepState::Failed(format!("{e:#}")));
    })?);
    crate::log!("ios llm loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.llm);
    on_step(native::Step::Llm, native::StepState::Done(format!("Qwen3 ready ({})", dev.llm)));
    if stopped() {
        bail!("startup cancelled");
    }

    on_step(native::Step::Voice, native::StepState::Running("Loading Qwen3-TTS voice clone (Metal)…".into()));
    let t = std::time::Instant::now();
    let tts_dir = resolve_str("METAL_TTS_MODEL", metal::DEFAULT_TTS_DIR);
    let wav = env("VOICE", "assets/voice/ref.wav");
    let ref_txt = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
        .with_context(|| format!("transcript for {wav}"))?;
    let lang = env("TTS_LANG", "chinese");
    let sp = Speaker::Metal(metal::MetalTts::new(&tts_dir, &wav, &ref_txt, &lang).inspect_err(|e| {
        on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
    })?);
    crate::log!("ios tts loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), dev.llm);
    on_step(native::Step::Voice, native::StepState::Done(format!("Voice ready ({})", dev.llm)));

    let idle_jpeg = av.jpeg(0).to_vec();
    let app = Arc::new(App {
        eng: Mutex::new(eng),
        av,
        idle_jpeg,
        llm: Mutex::new(llm),
        asr: Mutex::new(asr),
        tts: Mutex::new(sp),
        devices: dev.clone(),
        tts_device: dev.llm.clone(),
        zh: zh_voice(true),
    });
    crate::log!("ios models loaded in {:.1}s (standalone on-device {})", t_all.elapsed().as_secs_f32(), dev.llm);
    Ok(app)
}

/// Load every model in-process (zero Python, zero child services), keeping `av.canvas` lazy.
/// On Apple Silicon with Metal weights present (`BACKEND=auto|metal`), loads Candle Metal GPU Qwen3 + Qwen3-TTS
/// in parallel with OpenVINO CPU Wav2Lip + SenseVoiceSmall. Otherwise runs all models on OpenVINO GenAI.
#[cfg(not(target_os = "ios"))]
pub fn load_models(
    av: Arc<Avatar>,
    dev: &prereq::Devices,
    tts_url: Option<String>,
    on_step: &(impl Fn(native::Step, native::StepState) + Sync),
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
    let tts_model = default_tts_model();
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

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if explicit_tts_url.is_none() && explicit_llm_url.is_none() && bundle::use_metal() {
        let (metal_res, ov_res) = std::thread::scope(|s| {
            let metal_h = s.spawn(|| -> Result<(LlmBackend, Speaker)> {
                on_step(native::Step::Llm, native::StepState::Running("Loading Qwen3 LLM (Rust Metal GPU)…".into()));
                let t = std::time::Instant::now();
                let gguf = env("METAL_LLM_MODEL", metal::DEFAULT_LLM_GGUF);
                let tok = env("METAL_LLM_TOKENIZER", metal::DEFAULT_LLM_TOKENIZER);
                let llm = metal::MetalLlm::new(&gguf, &tok).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Llm, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("llm loaded in {:.1}s (Rust Metal GPU)", t.elapsed().as_secs_f32());
                on_step(native::Step::Llm, native::StepState::Done("LLM ready (Rust Metal GPU)".into()));

                on_step(native::Step::Voice, native::StepState::Running("Loading Qwen3-TTS (Rust Metal GPU)…".into()));
                let t = std::time::Instant::now();
                let tts_dir = env("METAL_TTS_MODEL", metal::DEFAULT_TTS_DIR);
                let wav = env("VOICE", "assets/voice/ref.wav");
                let ref_txt = std::fs::read_to_string(std::path::Path::new(&wav).with_extension("txt"))
                    .with_context(|| format!("transcript for {wav}"))?;
                let lang = env("TTS_LANG", "chinese");
                let sp = metal::MetalTts::new(&tts_dir, &wav, &ref_txt, &lang).inspect_err(|e| {
                    abort.store(true, Ordering::Relaxed);
                    on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
                })?;
                crate::log!("tts loaded + warmed in {:.1}s (Rust Metal GPU)", t.elapsed().as_secs_f32());
                on_step(native::Step::Voice, native::StepState::Done("Voice ready (Rust Metal GPU)".into()));
                Ok((LlmBackend::Metal(llm), Speaker::Metal(sp)))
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

            (metal_h.join().unwrap(), ov_h.join().unwrap())
        });
        let (llm, speaker) = metal_res?;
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
            tts_device: "Metal".into(),
            zh: zh_voice(true),
        });
        crate::log!("models loaded in {:.1}s (Rust Metal GPU + {})", t_all.elapsed().as_secs_f32(), dev.ov);
        return Ok(app);
    }

    let is_ov_clone = explicit_tts_url.is_none() && std::path::Path::new(&tts_model).join("openvino_talker_model.xml").is_file();
    let (voice_res, ov_res) = std::thread::scope(|s| {
        let voice_h = s.spawn(|| -> Result<Speaker> {
            let label = if explicit_tts_url.is_some() {
                "Warming up voice service…".into()
            } else {
                format!("Loading voice model ({tts_dev})…")
            };
            on_step(native::Step::Voice, native::StepState::Running(label));
            let t = std::time::Instant::now();
            let sp = tts(&tts_model, &tts_dev, explicit_tts_url.as_deref(), cache_dir).inspect_err(|e| {
                abort.store(true, Ordering::Relaxed);
                on_step(native::Step::Voice, native::StepState::Failed(format!("{e:#}")));
            })?;
            crate::log!("tts loaded in {:.1}s ({})", t.elapsed().as_secs_f32(), if explicit_tts_url.is_some() { "HTTP" } else { tts_dev.as_str() });
            on_step(native::Step::Voice, native::StepState::Done(format!("Voice ready ({tts_dev})")));
            Ok(sp)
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

    let speaker = voice_res?;
    let Some((eng, asr, llm)) = ov_res? else {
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
        tts_device: tts_dev,
        zh: zh_voice(explicit_tts_url.is_some() || is_ov_clone),
    });
    crate::log!("models loaded in {:.1}s", t_all.elapsed().as_secs_f32());
    Ok(app)
}

/// The web kiosk page and its WebSocket on `port` (also what phones use over the LAN / Tailscale).
#[cfg(not(target_os = "ios"))]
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

fn json(v: serde_json::Value) -> ChatMsg {
    ChatMsg::Text(v.to_string())
}

/// Client -> server: {"type":"offer","sdp"} (WebRTC, answered with {"type":"answer","sdp","alpha"}; with alpha the
/// video is the picture stacked over its cut-out mask), {"type":"chat","text","turn"},
/// binary [u16 turn, pcm16 16 kHz mic recording...], or {"type":"stop"}. Any new request also interrupts the reply in progress.
/// Server -> client: {"type":"user"|"bot"|"end"|"error", "turn", ...} and {"type":"speaking","on"} when speech starts/stops
/// showing. Video and audio go over WebRTC as one continuous stream (idle loop between sentences).
/// The client drops text tagged with a turn other than its latest.
#[cfg(not(target_os = "ios"))]
async fn session(ws: WebSocket, app: Arc<App>) {
    use futures_util::{SinkExt, StreamExt};
    let (mut sink, stream) = ws.split();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<ChatMsg>(256);
    let writer = tokio::spawn(async move {
        while let Some(m) = rx.recv().await {
            let ws_msg = match m {
                ChatMsg::Text(t) => Message::Text(t.into()),
                ChatMsg::Binary(b) => Message::Binary(b.into()),
            };
            if sink.send(ws_msg).await.is_err() {
                break;
            }
        }
    });
    let incoming = stream.take_while(|m| std::future::ready(m.is_ok())).filter_map(|m| {
        std::future::ready(match m.ok() {
            Some(Message::Text(t)) => Some(ChatMsg::Text(t.to_string())),
            Some(Message::Binary(b)) => Some(ChatMsg::Binary(b.to_vec())),
            _ => None,
        })
    });
    conversation(incoming, tx, app, Arc::new(stream::Player::default())).await; // drops the peer (media loop) and tx
    let _ = writer.await;
}

/// One visitor's conversation, whatever the transport: `incoming` client messages (see `session`), replies on `tx`,
/// speech scheduled on `player`. The web page attaches a WebRTC stream with an offer; the native window plays `player` itself.
pub(crate) async fn conversation(incoming: impl futures_util::Stream<Item = ChatMsg>, tx: Tx, app: Arc<App>, player: Arc<stream::Player>) {
    use futures_util::StreamExt;
    let mut stream = std::pin::pin!(incoming);
    let history = Arc::new(Mutex::new(vec![serde_json::json!({"role": "system", "content": system_prompt(app.zh, "")})]));
    #[cfg(not(target_os = "ios"))]
    let mut _peer: Option<stream::Peer> = None; // dropped (closed) with the session
    let mut running: Option<(tokio::task::JoinHandle<()>, Arc<AtomicBool>)> = None;
    while let Some(msg) = stream.next().await {
        let input = match msg {
            ChatMsg::Text(t) => {
                let v: serde_json::Value = serde_json::from_str(&t).unwrap_or_default();
                #[cfg(not(target_os = "ios"))]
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
            ChatMsg::Binary(b) if b.len() >= 2 => {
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
    #[cfg(not(target_os = "ios"))]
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
    #[cfg(not(target_os = "ios"))]
    let tracer = global::tracer("avatar");
    #[cfg(not(target_os = "ios"))]
    let cx = Otel::current_with_span(tracer.start("turn"));
    let text = match input {
        Input::Text(t) => Some(t),
        Input::Audio(pcm) => {
            let app_asr = app.clone();
            #[cfg(not(target_os = "ios"))]
            let span = tracer.start_with_context("asr", &cx);
            let (t, asr_kind) = tokio::task::spawn_blocking(move || {
                let mut g = app_asr.asr.lock().unwrap();
                let kind = g.label();
                (g.transcribe(&pcm).unwrap_or_default(), kind)
            })
            .await
            .unwrap_or_else(|_| (String::new(), "asr"));
            #[cfg(not(target_os = "ios"))]
            {
                drop(span);
                telemetry::m().asr.record(t0.elapsed().as_secs_f64(), &[]);
            }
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
    #[cfg(not(target_os = "ios"))]
    let turn_res = turn(app, msgs.clone(), tx.clone(), player, id, cancel, t0, cx.clone()).await;
    #[cfg(target_os = "ios")]
    let turn_res = turn(app, msgs.clone(), tx.clone(), player, id, cancel, t0).await;
    let end = match turn_res {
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
    #[cfg(not(target_os = "ios"))]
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
type Tx = tokio::sync::mpsc::Sender<ChatMsg>;

/// Returns the reply text; stops early (Ok, partial text) once `cancel` is set.
async fn turn(
    app: Arc<App>,
    messages: Vec<serde_json::Value>,
    tx: Tx,
    player: Arc<stream::Player>,
    id: u16,
    cancel: Arc<AtomicBool>,
    t0: std::time::Instant,
    #[cfg(not(target_os = "ios"))] cx: Otel,
) -> Result<String> {
    #[cfg(not(target_os = "ios"))]
    let tracer = global::tracer("avatar");
    let (stx, srx) = std::sync::mpsc::channel::<String>();
    let (app1, tx1, cancel1) = (app.clone(), tx.clone(), cancel.clone());
    #[cfg(not(target_os = "ios"))]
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
        #[cfg(not(target_os = "ios"))]
        {
            llm_span.set_attribute(KeyValue::new("chars", full.chars().count() as i64));
            llm_span.end();
        }
        Ok(speakable(&full))
    });
    // TTS runs one sentence ahead of lip-sync, so the next sentence is synthesised while this one is lip-synced
    let (ptx, prx) = std::sync::mpsc::sync_channel::<(Vec<f32>, u32)>(1);
    let (app2, cancel2) = (app.clone(), cancel.clone());
    #[cfg(not(target_os = "ios"))]
    let cx2 = cx.clone();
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
            #[cfg(not(target_os = "ios"))]
            let mut span = global::tracer("avatar").start_with_context("tts", &cx2);
            #[cfg(not(target_os = "ios"))]
            span.set_attribute(KeyValue::new("text", text.clone()));
            let (pcm, sr) = { app2.tts.lock().unwrap().speak(&text)? };
            #[cfg(not(target_os = "ios"))]
            {
                span.end();
                telemetry::m().tts_speed.record(pcm.len() as f64 / sr as f64 / t_tts.elapsed().as_secs_f64(), &[]);
            }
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
        #[cfg(not(target_os = "ios"))]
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
                #[cfg(not(target_os = "ios"))]
                telemetry::m().first_audio.record(t0.elapsed().as_secs_f64(), &[]);
                crate::log!("turn {id}: first audio ready {:.2}s, shown in {lead:.2}s", t0.elapsed().as_secs_f32());
            } else if let Some(end) = prev_end {
                // silence between this sentence and the previous one on the stream clock (0 = back to back)
                #[cfg(not(target_os = "ios"))]
                telemetry::m().gap.record(seg.start.saturating_sub(end) as f64 / FPS as f64, &[]);
                crate::log!("turn {id}: gap before sentence {n}: {:.2}s", seg.start.saturating_sub(end) as f32 / FPS as f32);
            }
            prev_end = Some(seg.start + seg.frames());
            let pcm16 = to_16k(&pcm, sr);
            let tl = std::time::Instant::now();
            #[cfg(not(target_os = "ios"))]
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
            #[cfg(not(target_os = "ios"))]
            {
                drop(span);
                telemetry::m().lipsync_speed.record(seg.frames() as f64 / FPS as f64 / tl.elapsed().as_secs_f64(), &[]);
            }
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
        let empty = select_knowledge(&md, "");
        assert!(empty.contains("银月狼族") && empty.chars().count() < md.chars().count() / 3);
        let unrelated = select_knowledge(&md, "附近有什么好吃的餐厅推荐吗？");
        assert!(unrelated.contains("银月"), "must keep core identity");
        assert!(unrelated.chars().count() < md.chars().count() / 3, "unrelated query should shrink prompt drastically");
        let self_q = select_knowledge(&md, "请简单介绍一下你自己");
        assert!(self_q.contains("银月狼族") && self_q.contains("青竹蜂云剑"));
        assert!(!self_q.contains("黄龙山之战"), "should omit unrelated war section");
        let bond_q = select_knowledge(&md, "你和韩立是什么关系？");
        assert!(bond_q.contains("青竹蜂云剑") && bond_q.contains("慕沛灵"));
        let war_q = select_knowledge(&md, "慕兰之战讲了什么？");
        assert!(war_q.contains("黄龙山之战"));
        let gear_q = select_knowledge(&md, "韩立的噬金虫和风雷翅有什么用？");
        assert!(gear_q.contains("风雷翅") && gear_q.contains("噬金虫") && gear_q.contains("风希"));
        let realm_q = select_knowledge(&md, "凡人修仙传有哪些修炼境界和灵根？");
        assert!(realm_q.contains("炼气") && realm_q.contains("化神") && realm_q.contains("四属性伪灵根"));
        let trad_q = select_knowledge(&md, "韓立在虛天殿得到了什麼法寶？");
        assert!(trad_q.contains("虚天鼎") && trad_q.contains("乾蓝冰焰"));
        let trad_self = select_knowledge(&md, "銀月和玲瓏是什麼關係？");
        assert!(trad_self.contains("雪玲") && trad_self.contains("珑梦"));
        let en_q = select_knowledge(&md, "Tell me about Han Li's green bottle and cultivation realms");
        assert!(en_q.contains("掌天瓶") && en_q.contains("炼气"));
        let en_nw = select_knowledge(&md, "Who is Nangong Wan?");
        assert!(en_nw.contains("掩月宗") && en_nw.contains("素女轮回功"));
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn parses_openai_sse_and_chunked() {
        assert_eq!(parse_sse_line("data: {\"choices\":[{\"delta\":{\"content\":\"你好\"}}]}\n").unwrap().as_deref(), Some("你好"));
        assert_eq!(parse_sse_line("data: [DONE]\n").unwrap(), None);
        assert_eq!(parse_sse_line(": keepalive\n").unwrap().as_deref(), Some(""));
        let decoded = decode_chunked(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n").unwrap();
        assert_eq!(decoded, b"hello world");
    }

    #[cfg(not(target_os = "ios"))]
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
