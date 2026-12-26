//! Native kiosk & mobile window (Rune, Linux / Windows / macOS / iOS): opens immediately (<0.4 s) on a dedicated
//! Preflight Check first screen (Hardware, Models & Assets, Connections) that runs checks live and
//! loads OpenVINO / Metal models before entering the animated Avatar screen.
//! Supports iPhone 15 Pro Max (Dynamic Island / Home Indicator safe areas, keyboard inset, haptics, 120 Hz ProMotion)
//! and iPhone Duo (foldable/unfolded dual-pane layout via `Cx::display_features()`).
use crate::ios_models::DownloadProgress;
use crate::lipsync::Avatar;
use crate::prereq::{self, Category, Check, Report, Status};
use crate::stream::{self, Patch};
use crate::vad::{self, Vad, VadOut};
use crate::{App as Kiosk, ChatMsg};
use anyhow::{Context as _, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use image::{GrayImage, RgbaImage};
use rune::{
    col, el, row, text, text_input, Align, App, AppSpec, BlurPolicy, Color, ColorScheme, Cursor, Cx,
    DisplayFeatureOrientation, El, Haptic, HapticOutcome, ImpactStrength, Pixels, ScrollSpec, TextEdit, TextStyle,
    Tx, Waker,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Screen {
    Preflight,
    Avatar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Avatar = 0,
    Voice = 1,
    Lipsync = 2,
    Asr = 3,
    Llm = 4,
}

impl Step {
    const ALL: [Step; 5] = [Step::Avatar, Step::Voice, Step::Lipsync, Step::Asr, Step::Llm];
    fn label(self) -> &'static str {
        match self {
            Step::Avatar => "Avatar",
            Step::Voice => "Voice / TTS",
            Step::Lipsync => "Lip-sync",
            Step::Asr => "Speech recognition",
            Step::Llm => "Language model",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepState {
    Pending,
    Running(String),
    Done(String),
    Failed(String),
}

/// Thread-safe event sender that wakes Rune's event loop whenever a background thread posts an event.
#[derive(Clone)]
struct EvTx {
    tx: mpsc::Sender<Ev>,
    wake: Arc<Mutex<Option<Waker>>>,
}

impl EvTx {
    fn channel() -> (Self, mpsc::Receiver<Ev>) {
        let (tx, rx) = mpsc::channel();
        (Self { tx, wake: Arc::new(Mutex::new(None)) }, rx)
    }

    fn attach_waker(&self, w: Waker) {
        *self.wake.lock().unwrap() = Some(w.clone());
        w();
    }

    fn send(&self, ev: Ev) -> bool {
        if self.tx.send(ev).is_err() {
            return false;
        }
        if let Some(w) = self.wake.lock().unwrap().as_ref() {
            w();
        }
        true
    }
}

/// Handle passed to the background startup loader to stream preflight checks, step progress, and the ready App.
#[derive(Clone)]
pub struct LoaderHandle {
    tx: EvTx,
    stop: Arc<AtomicBool>,
}

impl LoaderHandle {
    pub fn check(&self, check: Check) {
        let _ = self.tx.send(Ev::Check(check));
    }
    pub fn report(&self, report: Report) {
        let _ = self.tx.send(Ev::Report(report));
    }
    pub fn step(&self, step: Step, state: StepState) {
        let _ = self.tx.send(Ev::Step(step, state));
    }
    pub fn avatar(&self, av: Arc<Avatar>) {
        let _ = self.tx.send(Ev::Avatar(av));
    }
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
    pub fn ready(&self, app: Arc<Kiosk>) {
        let _ = self.tx.send(Ev::Ready(app));
    }
    pub fn failed(&self, err: String) {
        let _ = self.tx.send(Ev::Failed(err));
    }
}

/// Events into the UI thread.
enum Ev {
    FrameSize(u32, u32),
    Speaking(bool),
    Server(serde_json::Value),
    Speech(Vec<f32>), // a hands-free utterance, 16 kHz
    Status(&'static str),
    Check(Check),
    Report(Report),
    Step(Step, StepState),
    Avatar(Arc<Avatar>),
    Ready(Arc<Kiosk>),
    Failed(String),
    #[allow(dead_code)]
    DownloadProgress(DownloadProgress),
    #[allow(dead_code)]
    DownloadDone(Result<(), String>),
}

type StartFn = Arc<dyn Fn(Report, String, Option<Arc<Avatar>>, LoaderHandle, tokio::runtime::Handle) + Send + Sync>;

fn default_steps(av: Option<&Avatar>) -> [StepState; 5] {
    [
        av.map_or(StepState::Pending, |a| StepState::Done(format!("{} frames", a.len()))),
        StepState::Pending,
        StepState::Pending,
        StepState::Pending,
        StepState::Pending,
    ]
}

fn spawn_media(
    av: Arc<Avatar>,
    player: Arc<stream::Player>,
    pixels: Pixels,
    target_h: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    ev: EvTx,
    queue: Option<Arc<Mutex<Queue>>>,
) {
    std::thread::spawn(move || {
        if let Err(e) = media(&av, &player, &pixels, &target_h, &stop, &ev, queue) {
            crate::log!("native media loop: {e:#}");
        }
    });
}

fn cjk_fallback_families() -> &'static str {
    if cfg!(windows) {
        "Microsoft YaHei UI, Microsoft YaHei, SimHei"
    } else if cfg!(any(target_os = "macos", target_os = "ios")) {
        "PingFang SC, PingFang TC, Hiragino Sans GB"
    } else {
        "Noto Sans CJK SC, Noto Sans CJK TC, WenQuanYi Zen Hei, Droid Sans Fallback"
    }
}

fn on_memory_warning(s: &mut View, _tx: &mut Tx) -> bool {
    let before = s.msgs.len();
    if before > 12 {
        s.msgs.drain(..before - 12);
        crate::log!("native: memory warning — trimmed chat history ({before} -> {})", s.msgs.len());
        return true;
    }
    crate::log!("native: memory warning received");
    false
}

fn build_app(state: View, kiosk: bool) -> App<View> {
    let mut spec = AppSpec::without_init("銀月", (540.0, 860.0), view);
    spec.min_size = Some((360.0, 560.0));
    spec.setup = Some(|s: &mut View, wake: Waker| {
        s.ev_tx.attach_waker(wake);
    });
    spec.poll = Some(poll);

    let mut app = App::new(spec)
        .with_state(state)
        .args(std::iter::empty::<String>())
        .app_id("yinyue")
        .color_scheme(ColorScheme::Dark)
        .blur_policy(BlurPolicy::Auto)
        .on_memory_warning(on_memory_warning)
        .script_fallback(*b"Hani", cjk_fallback_families())
        .script_fallback(*b"Bopo", cjk_fallback_families());
    if kiosk {
        app = app.full_screen(true).keep_awake(true);
    }
    app
}

/// Configure iOS `AVAudioSession` for simultaneous speaker output and microphone capture
/// (`PlayAndRecord` + `DefaultToSpeaker` + Bluetooth HFP/A2DP) before `cpal` queries or opens RemoteIO.
/// Without this, iOS defaults to `SoloAmbient`, which reports 0 input channels and mutes when silent mode is on.
#[cfg(target_os = "ios")]
pub(crate) fn configure_ios_audio_session() {
    use objc2_avf_audio::{AVAudioSession, AVAudioSessionCategoryOptions, AVAudioSessionCategoryPlayAndRecord};
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        let session = AVAudioSession::sharedInstance();
        if let Some(cat) = AVAudioSessionCategoryPlayAndRecord {
            let opts = AVAudioSessionCategoryOptions::DefaultToSpeaker
                | AVAudioSessionCategoryOptions::AllowBluetoothHFP
                | AVAudioSessionCategoryOptions::AllowBluetoothA2DP;
            if let Err(e) = session.setCategory_withOptions_error(cat, opts) {
                crate::log!("ios: AVAudioSession setCategory failed: {e}");
            }
        }
        if let Err(e) = session.setActive_error(true) {
            crate::log!("ios: AVAudioSession setActive failed: {e}");
        }
    });
}

pub fn run(
    avatar_path: String,
    web_serving: Arc<AtomicBool>,
    rt: tokio::runtime::Handle,
    start: impl Fn(Report, String, Option<Arc<Avatar>>, LoaderHandle, tokio::runtime::Handle) + Send + Sync + 'static,
) -> Result<()> {
    #[cfg(target_os = "ios")]
    configure_ios_audio_session();
    let (ev_tx, ev_rx) = EvTx::channel();
    let player = Arc::new(stream::Player::default());
    let speaker = Speaker::start().map_err(|e| crate::log!("native: no speaker ({e:#}), running silent")).ok();
    let mic = Arc::new(MicState::new(ev_tx.clone()));
    mic.paused.store(true, Ordering::Relaxed); // paused until user enters the Avatar screen with models ready
    let mic_stream = start_mic(mic.clone()).map_err(|e| crate::log!("native: no microphone ({e:#})")).ok();
    let target_h = Arc::new(AtomicU32::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let speaker_queue = speaker.as_ref().map(|s| s.queue.clone());
    let avatar_pixels = Pixels::new();

    let loader = LoaderHandle { tx: ev_tx.clone(), stop: stop.clone() };
    let start_fn: StartFn = Arc::new(start);
    let (prereq_tx, prereq_rx) = tokio::sync::oneshot::channel::<bool>();

    // Run hardware, model, and connection checks immediately off-thread so the Preflight window opens
    // instantaneously and streams each check result live; when all checks pass, load models in parallel.
    {
        let (av_path, loader, rt, start_fn, mic_vad, web_flag) = (
            avatar_path.clone(),
            loader.clone(),
            rt.clone(),
            start_fn.clone(),
            mic.clone(),
            web_serving.clone(),
        );
        std::thread::spawn(move || {
            let report = prereq::run_streaming(
                &av_path,
                prereq::Options { web_serving: web_flag.load(Ordering::SeqCst) },
                |c| loader.check(c.clone()),
            );
            report.print();
            let ok = report.ok();
            let _ = prereq_tx.send(ok);
            loader.report(report.clone());
            if !ok {
                return;
            }
            // Upgrade VAD to neural Silero VAD v5 in parallel while models load.
            let cache_dir = report.devices.cache_dir.clone();
            std::thread::spawn(move || {
                let neural = Vad::auto(cache_dir.as_deref());
                if neural.is_neural() {
                    *mic_vad.vad.lock().unwrap() = neural;
                }
            });
            start_fn(report, av_path, None, loader, rt);
        });
    }

    let kiosk = std::env::var("KIOSK").is_ok_and(|v| v == "1");
    let has_mic = mic_stream.is_some();
    let mut state = View {
        screen: Screen::Preflight,
        kiosk,
        entered_once: false,
        checking: true,
        checks: Vec::new(),
        category_filter: None,
        web_serving,
        avatar_pixels,
        frame_size: None,
        msgs: Vec::new(),
        bot_open: false,
        status: String::new(),
        busy: false,
        speaking: false,
        turn: 0,
        input: TextEdit::default(),
        send: None,
        mic,
        has_mic,
        target_h,
        stop: stop.clone(),
        player,
        speaker_queue,
        ev_tx,
        ev_rx,
        loader,
        rt: rt.clone(),
        start_fn,
        report: None,
        avatar_path,
        avatar: None,
        media_started: false,
        steps: default_steps(None),
        loading: false,
        load_err: None,
        downloading: false,
        download_progress: None,
        download_err: None,
        spinner: 0,
        last_spin: -1.0,
    };
    state.update_loading_status();

    let app = build_app(state, kiosk);
    let handle = app.handle();
    let shutdown = Arc::new(tokio::sync::Notify::new());
    {
        let stop_sig = stop.clone();
        let shutdown_sig = shutdown.clone();
        rt.spawn(async move {
            crate::shutdown_signal().await;
            stop_sig.store(true, Ordering::SeqCst);
            handle.quit();
            shutdown_sig.notify_waiters();
        });
    }

    if let Err(e) = app.try_run() {
        crate::log!("native: cannot open a window: {e}");
        // Keep serving the web UI when running headless (e.g. a monitor-less kiosk NUC) until signalled.
        #[cfg(not(target_os = "ios"))]
        if crate::env("PORT", "8090") != "0" && !stop.load(Ordering::SeqCst) {
            let prereq_ok = rt.block_on(async {
                tokio::select! {
                    res = prereq_rx => res.unwrap_or(false),
                    _ = shutdown.notified() => false,
                }
            });
            if prereq_ok && !stop.load(Ordering::SeqCst) {
                crate::log!("native: running headless (web server only)");
                rt.block_on(shutdown.notified());
            } else if !stop.load(Ordering::SeqCst) {
                crate::log!("native: prerequisite checks failed in headless mode");
            }
        }
        #[cfg(target_os = "ios")]
        let _ = prereq_rx;
    }

    stop.store(true, Ordering::SeqCst);
    drop((speaker, mic_stream)); // the audio streams live as long as the window
    Ok(())
}

/// Loop frames scaled to the window (straight-alpha sRGB RGBA8: what Rune's `Pixels` takes), plus how to paste a patch.
struct Frames {
    base: Vec<RgbaImage>,
    k: f32,    // picture px -> scaled px
    left: u32, // picture columns trimmed on the left (transparent in every frame)
    has_alpha: bool,
}

impl Frames {
    fn new(av: &Avatar, h: u32) -> Result<Self> {
        let (pw, ph) = av.pic_size();
        let h = h.clamp(64, ph);
        let k = h as f32 / ph as f32;
        let n = av.len();
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let per = n.div_ceil(workers);

        // Decode all alpha JPEGs ONCE in parallel, then derive trim bounds from those buffers.
        let alphas: Option<Vec<GrayImage>> = match av.alpha(0) {
            None => None,
            Some(_) => {
                let mut decoded = vec![GrayImage::new(1, 1); n];
                std::thread::scope(|s| {
                    let jobs: Vec<_> = decoded
                        .chunks_mut(per)
                        .enumerate()
                        .map(|(c, chunk)| {
                            s.spawn(move || -> Result<()> {
                                for (j, dst) in chunk.iter_mut().enumerate() {
                                    *dst = image::load_from_memory(av.alpha(c * per + j).unwrap())?.to_luma8();
                                }
                                Ok(())
                            })
                        })
                        .collect();
                    jobs.into_iter().try_for_each(|j| j.join().unwrap())
                })?;
                Some(decoded)
            }
        };

        // Trim columns that are transparent in every frame so she stays centred in the window whatever the crop.
        let (left, right) = match &alphas {
            None => (0, pw),
            Some(list) => {
                let mut cols = vec![false; pw as usize];
                for a in list {
                    let aw = a.width() as usize;
                    for row in a.as_raw().chunks_exact(aw) {
                        for (x, &v) in row.iter().take(cols.len()).enumerate() {
                            if v > 24 {
                                cols[x] = true;
                            }
                        }
                    }
                }
                let l = cols.iter().position(|&c| c).unwrap_or(0) as u32;
                let r = cols.iter().rposition(|&c| c).map_or(pw, |r| r as u32 + 1);
                let m = (r - l) / 50; // small margin
                (l.saturating_sub(m), (r + m).min(pw))
            }
        };

        let cw = (right - left).max(1);
        let w = ((cw as f32 * k).round() as u32).max(1);
        let mut base = vec![RgbaImage::new(1, 1); n];
        let alphas_ref = alphas.as_deref();
        std::thread::scope(|s| {
            let jobs: Vec<_> = base
                .chunks_mut(per)
                .enumerate()
                .map(|(c, chunk)| {
                    s.spawn(move || -> Result<()> {
                        for (j, dst) in chunk.iter_mut().enumerate() {
                            let i = c * per + j;
                            let rgb = image::load_from_memory(av.jpeg(i))?.to_rgb8();
                            let (rw, rh) = (rgb.width() as usize, rgb.height() as usize);
                            let rgb_raw = rgb.as_raw();
                            let mut rgba_buf = vec![0u8; (cw * ph * 4) as usize];
                            if let Some(a) = alphas_ref.map(|v| &v[i]) {
                                let (aw, ah) = (a.width() as usize, a.height() as usize);
                                let a_raw = a.as_raw();
                                for y in 0..ph as usize {
                                    let ry = y.min(rh - 1) * rw;
                                    let ay = y.min(ah - 1) * aw;
                                    let drow = &mut rgba_buf[y * cw as usize * 4..(y + 1) * cw as usize * 4];
                                    for x in 0..cw as usize {
                                        let sx = x + left as usize;
                                        let ro = (ry + sx.min(rw - 1)) * 3;
                                        let d = x * 4;
                                        drow[d] = rgb_raw[ro];
                                        drow[d + 1] = rgb_raw[ro + 1];
                                        drow[d + 2] = rgb_raw[ro + 2];
                                        drow[d + 3] = a_raw[ay + sx.min(aw - 1)];
                                    }
                                }
                            } else {
                                for y in 0..ph as usize {
                                    let ry = y.min(rh - 1) * rw;
                                    let drow = &mut rgba_buf[y * cw as usize * 4..(y + 1) * cw as usize * 4];
                                    for x in 0..cw as usize {
                                        let sx = x + left as usize;
                                        let ro = (ry + sx.min(rw - 1)) * 3;
                                        let d = x * 4;
                                        drow[d] = rgb_raw[ro];
                                        drow[d + 1] = rgb_raw[ro + 1];
                                        drow[d + 2] = rgb_raw[ro + 2];
                                        drow[d + 3] = 255;
                                    }
                                }
                            }
                            let rgba = RgbaImage::from_raw(cw, ph, rgba_buf).unwrap();
                            *dst = image::imageops::resize(&rgba, w, h, image::imageops::FilterType::Triangle);
                        }
                        Ok(())
                    })
                })
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap())
        })?;
        Ok(Self { base, k, left, has_alpha: alphas.is_some() })
    }

    fn write_frame(&self, t: u64, patch: Option<&Patch>, dst: &mut Vec<u8>) -> (u32, u32) {
        let base = &self.base[t as usize % self.base.len()];
        let (w, h) = (base.width(), base.height());
        dst.clear();
        dst.extend_from_slice(base.as_raw());
        if let Some(p) = patch {
            let px0 = p.x.saturating_sub(self.left);
            let (x0, y0) = ((px0 as f32 * self.k).round() as u32, (p.y as f32 * self.k).round() as u32);
            let x1 = (((px0 + p.img.width()) as f32 * self.k).round() as u32).min(w);
            let y1 = (((p.y + p.img.height()) as f32 * self.k).round() as u32).min(h);
            if x1 > x0 && y1 > y0 {
                let (sw, sh) = (x1 - x0, y1 - y0);
                let small = image::imageops::resize(&p.img, sw, sh, image::imageops::FilterType::Triangle);
                let iw = w as usize;
                let src = small.as_raw();
                let (x0, y0, sw, sh) = (x0 as usize, y0 as usize, sw as usize, sh as usize);
                for y in 0..sh {
                    let srow = &src[y * sw * 3..(y + 1) * sw * 3];
                    let drow = &mut dst[((y0 + y) * iw + x0) * 4..((y0 + y) * iw + x0 + sw) * 4];
                    for x in 0..sw {
                        let (s, d) = (x * 3, x * 4);
                        // Straight RGBA; the mouth moves inside the cut-out so keep existing alpha in drow[d + 3]
                        drow[d] = srow[s];
                        drow[d + 1] = srow[s + 1];
                        drow[d + 2] = srow[s + 2];
                    }
                }
            }
        }
        (w, h)
    }
}

/// Media thread: frame clock -> scaled RGBA frame pushed into Rune's `Pixels` (zero view rebuilds per frame),
/// audio to the speaker. Video is held back AV_DELAY frames (default 2 = 80 ms) to match the audio's path
/// through the speaker queue and device buffer.
fn media(
    av: &Avatar,
    player: &stream::Player,
    pixels: &Pixels,
    target_h: &AtomicU32,
    stop: &AtomicBool,
    ev: &EvTx,
    queue: Option<Arc<Mutex<Queue>>>,
) -> Result<()> {
    let h = loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        match target_h.load(Ordering::Relaxed) {
            0 => std::thread::sleep(Duration::from_millis(20)),
            h => break h,
        }
    };
    let t = std::time::Instant::now();
    let frames = Frames::new(av, h)?;
    let (fw, fh) = (frames.base[0].width(), frames.base[0].height());
    crate::log!(
        "native: {} frames scaled to {}x{} in {:.1}s{}",
        frames.base.len(),
        fw,
        fh,
        t.elapsed().as_secs_f32(),
        if frames.has_alpha { " (cut-out)" } else { "" }
    );
    let delay: usize = crate::env("AV_DELAY", "2").parse().unwrap_or(2);
    let mut held: VecDeque<(u32, u32, Vec<u8>)> = VecDeque::with_capacity(delay + 2);
    let mut spare: Vec<Vec<u8>> = Vec::with_capacity(2);
    let mut sent_size = false;
    let ev1 = ev.clone();
    stream::clock_loop(player, stop, move |on| { let _ = ev1.send(Ev::Speaking(on)); }, |t, patch, pcm| {
        let mut buf = spare.pop().unwrap_or_default();
        let (w, h) = frames.write_frame(t, patch, &mut buf);
        held.push_back((w, h, buf));
        if held.len() > delay {
            let (w, h, buf) = held.pop_front().unwrap();
            let recycled = pixels.replace(w, h, buf);
            if !recycled.is_empty() && spare.len() < 2 {
                spare.push(recycled);
            }
            if !sent_size {
                sent_size = true;
                if !ev.send(Ev::FrameSize(w, h)) {
                    stop.store(true, Ordering::Relaxed); // window gone
                }
            }
        }
        if let Some(q) = &queue {
            q.lock().unwrap().push(pcm);
        }
        Ok(())
    })
}

/// Speaker queue: 48 kHz mono in, the device's rate out (linear interpolation, continuous across pushes).
struct Queue {
    buf: VecDeque<f32>,
    rate: u32,
    rs: Resampler,
}

impl Queue {
    fn push(&mut self, pcm: &[f32]) {
        self.rs.push(pcm, &mut self.buf);
        let max = self.rate as usize / 4; // the frame clock and the sound card drift apart: never queue more than 250 ms
        if self.buf.len() > max {
            let extra = self.buf.len() - self.rate as usize / 10;
            self.buf.drain(..extra);
        }
    }
}

struct Resampler {
    step: f64, // input samples per output sample
    pos: f64,  // read position; -1 = the last sample of the previous push
    prev: f32,
}

impl Resampler {
    fn new(from: u32, to: u32) -> Self {
        Self { step: from as f64 / to as f64, pos: 0.0, prev: 0.0 }
    }
    fn push(&mut self, input: &[f32], out: &mut VecDeque<f32>) {
        let n = input.len() as f64;
        if input.is_empty() {
            return;
        }
        let at = |i: isize| if i < 0 { self.prev } else { input[i as usize] };
        while self.pos < n - 1.0 {
            let i = self.pos.floor();
            let f = (self.pos - i) as f32;
            out.push_back(at(i as isize) * (1.0 - f) + at(i as isize + 1) * f);
            self.pos += self.step;
        }
        self.pos -= n;
        self.prev = input[input.len() - 1];
    }
}

struct Speaker {
    queue: Arc<Mutex<Queue>>,
    _stream: cpal::Stream,
}

impl Speaker {
    fn start() -> Result<Self> {
        let dev = cpal::default_host().default_output_device().context("no output device")?;
        let cfg = dev.default_output_config()?.config();
        let (rate, ch) = (cfg.sample_rate, cfg.channels as usize);
        let queue = Arc::new(Mutex::new(Queue { buf: VecDeque::new(), rate, rs: Resampler::new(stream::SR, rate) }));
        let q = queue.clone();
        let s = dev.build_output_stream::<f32, _, _>(
            cfg,
            move |out, _| {
                let mut q = q.lock().unwrap();
                for f in out.chunks_mut(ch) {
                    f.fill(q.buf.pop_front().unwrap_or(0.0));
                }
            },
            |e| crate::log!("speaker: {e}"),
            None,
        )?;
        s.play()?;
        crate::log!("native: speaker {rate} Hz, {ch} ch");
        Ok(Self { queue, _stream: s })
    }
}

/// Microphone: push-to-talk recording and the hands-free voice detector, at 16 kHz in 8 ms blocks (as the web page).
struct MicState {
    rec: AtomicBool,
    hands_free: AtomicBool,
    paused: AtomicBool, // she is thinking, talking, or still on Preflight: hands-free must not fire
    held: Mutex<Vec<f32>>,
    vad: Mutex<Vad>,
    ev: EvTx,
}

impl MicState {
    fn new(ev: EvTx) -> Self {
        Self {
            rec: false.into(),
            hands_free: false.into(),
            paused: false.into(),
            held: Mutex::default(),
            vad: Mutex::new(Vad::default()),
            ev,
        }
    }

    fn block(&self, b: &[f32; vad::BLOCK]) {
        if self.rec.load(Ordering::Relaxed) {
            self.held.lock().unwrap().extend_from_slice(b);
        }
        let mut vad = self.vad.lock().unwrap();
        if !self.hands_free.load(Ordering::Relaxed) || self.paused.load(Ordering::Relaxed) || self.rec.load(Ordering::Relaxed) {
            vad.reset();
            return;
        }
        match vad.push(b) {
            Some(VadOut::Started) => { let _ = self.ev.send(Ev::Status("Listening…")); }
            Some(VadOut::Speech(s)) => { let _ = self.ev.send(Ev::Speech(s)); }
            Some(VadOut::TooShort) => { let _ = self.ev.send(Ev::Status("Hands-free: listening")); }
            None => {}
        }
    }
}

fn start_mic(st: Arc<MicState>) -> Result<cpal::Stream> {
    let dev = cpal::default_host().default_input_device().context("no input device")?;
    let cfg = dev.default_input_config()?.config();
    let (rate, ch) = (cfg.sample_rate, cfg.channels as usize);
    let (mut rs, mut pending, mut mono) =
        (Resampler::new(rate, 16_000), VecDeque::with_capacity(2048), Vec::with_capacity(4096));
    let mut block = [0f32; vad::BLOCK];
    let s = dev.build_input_stream::<f32, _, _>(
        cfg,
        move |data, _| {
            mono.clear();
            mono.extend(data.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
            rs.push(&mono, &mut pending);
            while pending.len() >= vad::BLOCK {
                for s in &mut block {
                    *s = pending.pop_front().unwrap();
                }
                st.block(&block);
            }
        },
        |e| crate::log!("microphone: {e}"),
        None,
    )?;
    s.play()?;
    crate::log!("native: microphone {rate} Hz, {ch} ch");
    Ok(s)
}

struct View {
    screen: Screen,
    kiosk: bool,
    entered_once: bool,
    checking: bool,
    checks: Vec<Check>,
    category_filter: Option<Category>,
    web_serving: Arc<AtomicBool>,
    avatar_pixels: Pixels,
    frame_size: Option<(u32, u32)>,
    msgs: Vec<(bool, String)>, // (from the visitor, text)
    bot_open: bool,            // the last bot bubble is still receiving text
    status: String,
    busy: bool,
    speaking: bool,
    turn: u16,
    input: TextEdit,
    send: Option<tokio::sync::mpsc::Sender<ChatMsg>>,
    mic: Arc<MicState>,
    has_mic: bool,
    target_h: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    player: Arc<stream::Player>,
    speaker_queue: Option<Arc<Mutex<Queue>>>,
    ev_tx: EvTx,
    ev_rx: mpsc::Receiver<Ev>,
    loader: LoaderHandle,
    rt: tokio::runtime::Handle,
    start_fn: StartFn,
    report: Option<Report>,
    avatar_path: String,
    avatar: Option<Arc<Avatar>>,
    media_started: bool,
    steps: [StepState; 5],
    loading: bool,
    load_err: Option<String>,
    downloading: bool,
    download_progress: Option<DownloadProgress>,
    download_err: Option<String>,
    spinner: usize,
    last_spin: f64,
}

impl View {
    fn is_ready(&self) -> bool {
        self.send.is_some()
    }
    fn checks_ok(&self) -> bool {
        self.report.as_ref().is_some_and(Report::ok)
    }
    fn checks_failed(&self) -> bool {
        self.report.as_ref().is_some_and(|r| !r.ok())
    }
    fn can_enter(&self) -> bool {
        !self.checking && self.checks_ok() && self.is_ready() && self.load_err.is_none()
    }
    fn steps_done(&self) -> usize {
        self.steps.iter().filter(|s| matches!(s, StepState::Done(_))).count()
    }
    fn not_ready_msg(&self) -> &'static str {
        if self.checking {
            "Checking prerequisites…"
        } else if self.loading {
            "Still loading models…"
        } else {
            "Not ready — check prerequisites"
        }
    }
    fn idle_status(&mut self) {
        self.status = if self.busy {
            "Thinking…"
        } else if self.mic.hands_free.load(Ordering::Relaxed) {
            "Hands-free: listening"
        } else {
            ""
        }
        .into();
    }
    fn update_loading_status(&mut self) {
        if self.is_ready() {
            return;
        }
        if self.checking {
            self.status = "Checking hardware, models & connections…".into();
            return;
        }
        if self.checks_failed() {
            self.status = "Setup required — fix failed checks".into();
            return;
        }
        if self.load_err.is_some() {
            self.status = "Startup failed — click Re-check".into();
            return;
        }
        let active: Vec<&str> = self
            .steps
            .iter()
            .filter_map(|s| match s {
                StepState::Running(msg) => Some(msg.as_str()),
                _ => None,
            })
            .collect();
        self.status = if active.is_empty() { "Starting engines…".into() } else { active.join(" · ") };
    }
    fn sync_pause(&self) {
        self.mic.paused.store(
            self.screen != Screen::Avatar || !self.is_ready() || self.busy || self.speaking,
            Ordering::Relaxed,
        );
    }
    fn enter_avatar(&mut self, tx: &mut Tx) {
        if !self.can_enter() {
            return;
        }
        self.screen = Screen::Avatar;
        self.entered_once = true;
        self.sync_pause();
        self.idle_status();
        tx.haptic(Haptic::Notify(HapticOutcome::Success));
        // On desktop, focus the chat box immediately; on iOS, avoid popping the virtual keyboard unprompted.
        if !cfg!(target_os = "ios") {
            tx.focus("chat-input", false);
        }
    }
    fn open_preflight(&mut self, tx: &mut Tx) {
        self.screen = Screen::Preflight;
        self.sync_pause();
        tx.haptic(Haptic::Selection);
        if self.can_enter() {
            tx.focus("enter-avatar", false);
        }
    }
    fn toggle_category(&mut self, cat: Category, tx: &mut Tx) {
        self.category_filter = if self.category_filter == Some(cat) { None } else { Some(cat) };
        tx.haptic(Haptic::Selection);
    }
    #[cfg_attr(not(target_os = "ios"), allow(dead_code))]
    fn start_ios_model_download(&mut self, tx: &mut Tx) {
        if self.downloading || self.checking || self.loading {
            return;
        }
        self.downloading = true;
        self.download_err = None;
        self.download_progress = None;
        self.last_spin = -1.0;
        self.status = "Downloading offline AI models…".into();
        tx.haptic(Haptic::Impact(ImpactStrength::Medium));
        tx.wake_after(Duration::from_millis(120));
        let ev = self.ev_tx.clone();
        std::thread::spawn(move || {
            let res = crate::ios_models::download_missing(|p| {
                let _ = ev.send(Ev::DownloadProgress(p));
            });
            let _ = ev.send(Ev::DownloadDone(res.map_err(|e| format!("{e:#}"))));
        });
    }
    /// A new request: replies tagged with older turns are dropped.
    fn start(&mut self) {
        self.turn = self.turn.wrapping_add(1);
        self.bot_open = false;
        self.busy = true;
        self.sync_pause();
    }
    fn add(&mut self, user: bool, text: String) {
        self.msgs.push((user, text));
        if self.msgs.len() > 50 {
            self.msgs.remove(0);
        }
    }
    fn submit_input(&mut self, tx: &mut Tx) {
        if !self.is_ready() {
            self.status = self.not_ready_msg().into();
            return;
        }
        let text = self.input.text.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.input.replace_text("");
        self.send_text(text);
        tx.haptic(Haptic::Impact(ImpactStrength::Light));
        if !cfg!(target_os = "ios") {
            tx.focus("chat-input", false);
        }
    }
    fn send_text(&mut self, text: String) {
        let Some(send) = self.send.clone() else {
            self.status = self.not_ready_msg().into();
            return;
        };
        self.start();
        self.add(true, text.clone());
        self.status = "Thinking…".into();
        let _ = send.try_send(ChatMsg::Text(
            serde_json::json!({"type": "chat", "text": text, "turn": self.turn}).to_string(),
        ));
    }
    fn send_speech(&mut self, pcm: Vec<f32>) {
        let Some(send) = self.send.clone() else {
            self.status = self.not_ready_msg().into();
            return;
        };
        self.start();
        let mut b = self.turn.to_le_bytes().to_vec();
        b.extend(pcm.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
        self.status = "Thinking…".into();
        let _ = send.try_send(ChatMsg::Binary(b));
    }
    /// Interrupt her: the server drops the queued speech and the stream returns to the idle loop.
    fn barge_in(&mut self) {
        if let Some(send) = &self.send {
            if self.busy || self.speaking {
                self.turn = self.turn.wrapping_add(1);
                self.bot_open = false;
                self.busy = false;
                self.sync_pause();
                let _ = send.try_send(ChatMsg::Text(r#"{"type":"stop"}"#.into()));
            }
        }
    }
    fn mic_down(&mut self, tx: &mut Tx) {
        if !self.is_ready() {
            self.status = self.not_ready_msg().into();
            return;
        }
        if !self.has_mic {
            self.status = "Microphone unavailable".into();
            return;
        }
        self.barge_in();
        self.mic.held.lock().unwrap().clear();
        self.mic.rec.store(true, Ordering::Relaxed);
        self.status = "Listening… release to send".into();
        tx.haptic(Haptic::Impact(ImpactStrength::Medium));
    }
    fn mic_up(&mut self, tx: &mut Tx) {
        if !self.mic.rec.swap(false, Ordering::Relaxed) {
            return;
        }
        tx.haptic(Haptic::Impact(ImpactStrength::Light));
        let pcm = std::mem::take(&mut *self.mic.held.lock().unwrap());
        if pcm.len() < 16_000 * 3 / 10 {
            self.status = "Too short – hold the button while you speak".into();
            return;
        }
        self.send_speech(pcm);
    }
    fn toggle_hands_free(&mut self, tx: &mut Tx) {
        if !self.is_ready() {
            self.status = self.not_ready_msg().into();
            return;
        }
        if !self.has_mic {
            self.status = "Microphone unavailable".into();
            return;
        }
        let on = !self.mic.hands_free.fetch_xor(true, Ordering::Relaxed);
        self.mic.vad.lock().unwrap().reset();
        self.status = if on { "Hands-free: listening" } else { "" }.into();
        tx.haptic(Haptic::Selection);
    }
    fn recheck(&mut self, tx: &mut Tx) {
        if self.checking || self.loading || self.downloading {
            return;
        }
        let already_ready = self.is_ready();
        self.checking = true;
        self.checks.clear();
        self.report = None;
        self.last_spin = -1.0;
        self.load_err = None;
        if !already_ready {
            self.steps = default_steps(self.avatar.as_deref());
        }
        self.update_loading_status();
        tx.wake_after(Duration::from_millis(120));
        let (avatar_path, existing_av, loader, rt, start_fn, web_serving) = (
            self.avatar_path.clone(),
            self.avatar.clone(),
            self.loader.clone(),
            self.rt.clone(),
            self.start_fn.clone(),
            self.web_serving.clone(),
        );
        std::thread::spawn(move || {
            let report = prereq::run_streaming(
                &avatar_path,
                prereq::Options { web_serving: web_serving.load(Ordering::SeqCst) },
                |c| loader.check(c.clone()),
            );
            report.print();
            let ok = report.ok();
            loader.report(report.clone());
            if !ok || already_ready {
                return;
            }
            start_fn(report, avatar_path, existing_av, loader, rt);
        });
    }

    fn on_event(&mut self, e: Ev, tx: &mut Tx) {
        match e {
            Ev::FrameSize(w, h) => {
                self.frame_size = Some((w, h));
            }
            Ev::Speaking(on) => {
                self.speaking = on;
                self.sync_pause();
                if self.is_ready() {
                    if on {
                        self.status = "Speaking…".into();
                    } else {
                        self.idle_status();
                    }
                }
            }
            Ev::Speech(pcm) => {
                if self.screen == Screen::Avatar && self.is_ready() && !self.busy && !self.speaking {
                    self.send_speech(pcm);
                }
            }
            Ev::Status(s) => {
                if self.is_ready() {
                    self.status = s.into();
                }
            }
            Ev::Check(check) => {
                self.checks.push(check);
            }
            Ev::Report(report) => {
                let ok = report.ok();
                self.checking = false;
                self.checks = report.checks.clone();
                self.report = Some(report);
                if !ok {
                    self.loading = false;
                } else if !self.is_ready() {
                    self.loading = true;
                } else if self.screen == Screen::Preflight {
                    tx.focus("enter-avatar", false);
                }
                self.update_loading_status();
            }
            Ev::Step(step, state) => {
                self.steps[step as usize] = state;
                self.update_loading_status();
            }
            Ev::Avatar(av) => {
                if !self.media_started {
                    self.media_started = true;
                    spawn_media(
                        av.clone(),
                        self.player.clone(),
                        self.avatar_pixels.clone(),
                        self.target_h.clone(),
                        self.stop.clone(),
                        self.ev_tx.clone(),
                        self.speaker_queue.clone(),
                    );
                }
                self.avatar = Some(av);
            }
            Ev::Ready(app) => {
                let (in_tx, in_rx) = tokio::sync::mpsc::channel::<ChatMsg>(64);
                let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<ChatMsg>(256);
                let incoming = futures_util::stream::unfold(in_rx, |mut r| async move { r.recv().await.map(|m| (m, r)) });
                self.rt.spawn(crate::conversation(incoming, out_tx, app, self.player.clone()));
                let ev = self.ev_tx.clone();
                self.rt.spawn(async move {
                    while let Some(m) = out_rx.recv().await {
                        if let ChatMsg::Text(t) = m {
                            let _ = ev.send(Ev::Server(serde_json::from_str(&t).unwrap_or_default()));
                        }
                    }
                });
                self.send = Some(in_tx);
                self.loading = false;
                self.load_err = None;
                self.sync_pause();
                self.idle_status();
                if self.kiosk && !self.entered_once && self.checks_ok() {
                    self.enter_avatar(tx);
                } else if self.screen == Screen::Preflight {
                    tx.focus("enter-avatar", false);
                }
            }
            Ev::Failed(err) => {
                self.loading = false;
                self.load_err = Some(err);
                self.update_loading_status();
            }
            Ev::DownloadProgress(p) => {
                self.download_progress = Some(p);
            }
            Ev::DownloadDone(res) => {
                self.downloading = false;
                match res {
                    Ok(()) => {
                        self.download_progress = None;
                        self.download_err = None;
                        tx.haptic(Haptic::Notify(HapticOutcome::Success));
                        self.recheck(tx);
                    }
                    Err(e) => {
                        self.download_err = Some(e);
                        tx.haptic(Haptic::Notify(HapticOutcome::Error));
                    }
                }
            }
            Ev::Server(m) => {
                if m["turn"].as_u64() != Some(self.turn as u64) {
                    return; // stale reply from an interrupted turn
                }
                let text = m["text"].as_str().unwrap_or_default().to_string();
                match m["type"].as_str() {
                    Some("user") => self.add(true, if text.is_empty() { "(didn’t catch that)".into() } else { text }),
                    Some("bot") => {
                        if !self.bot_open {
                            self.add(false, String::new());
                            self.bot_open = true;
                        }
                        let last = &mut self.msgs.last_mut().unwrap().1;
                        last.push_str(&text);
                        *last = last.replace("<think>", "").replace("</think>", "").trim_start().to_string();
                    }
                    t => {
                        self.busy = false;
                        self.bot_open = false;
                        self.sync_pause();
                        if t == Some("error") {
                            self.status = format!("Error: {text}");
                        } else if !self.speaking {
                            self.idle_status();
                        }
                    }
                }
            }
        }
    }
}

fn poll(s: &mut View, now: f64, tx: &mut Tx) -> bool {
    let mut changed = false;
    while let Ok(ev) = s.ev_rx.try_recv() {
        s.on_event(ev, tx);
        changed = true;
    }
    if s.checking || s.loading || s.downloading {
        if s.last_spin < 0.0 {
            s.last_spin = now;
        } else if now - s.last_spin >= 0.12 {
            s.spinner = s.spinner.wrapping_add(1);
            s.last_spin = now;
            changed = true;
        }
        tx.wake_after(Duration::from_millis(120));
    }
    changed
}

const BG: u32 = 0x0e0f12;
const SURFACE: u32 = 0x151820;
const PANEL: u32 = 0x181a20;
const BORDER: u32 = 0x282d3a;
const ACCENT: u32 = 0x4f8cff;
const REC: u32 = 0xe5484d;
const OK: u32 = 0x3dd68c;
const WARN: u32 = 0xf5a623;
const FAIL: u32 = 0xe5484d;
const TEXT: u32 = 0xe8e8ea;
const TEXT_SUB: u32 = 0xb4b8c4;
const MUTED: u32 = 0x8a8d96;
const DISABLED: u32 = 0x262a33;

fn ts(size: f32, weight: f32) -> TextStyle {
    TextStyle::new(size, weight)
}

fn cat_key(cat: Category) -> &'static str {
    match cat {
        Category::Hardware => "cat-hardware",
        Category::Models => "cat-models",
        Category::Connections => "cat-connections",
    }
}

/// Layout geometry derived from Rune's live viewport, safe areas (Dynamic Island / Home Indicator),
/// virtual keyboard inset, and foldable hinge/crease (`Cx::display_features()`).
#[derive(Clone, Copy, Debug)]
struct Layout {
    u: f32,
    sa_top: f32,
    sa_right: f32,
    sa_bottom: f32,
    sa_left: f32,
    kb: f32,
    /// When `Some((left_pane_w, hinge_gap))`, renders the iPhone Duo / foldable side-by-side split layout.
    dual_pane: Option<(f32, f32)>,
}

impl Layout {
    fn bottom_inset(&self) -> f32 {
        self.sa_bottom.max(self.kb)
    }
}

fn preflight_screen(s: &View, lay: Layout) -> El {
    let u = lay.u;
    const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let spin = SPIN[s.spinner % SPIN.len()];
    let ready = s.is_ready();
    let checks_ok = s.checks_ok();
    let failed = s.checks_failed() || s.load_err.is_some();
    let fails = s.report.as_ref().map_or(0, Report::failures);
    let warns = s.report.as_ref().map_or(0, Report::warnings);
    let done_steps = s.steps_done();
    let can_enter = s.can_enter();
    let missing_mb = if cfg!(target_os = "ios") && !s.checking && s.checks_failed() {
        crate::ios_models::missing_approx_mb()
    } else {
        0
    };

    // Header badge
    let (badge_text, badge_fg, badge_bg, badge_border) = if s.downloading {
        (format!("{spin} Downloading…"), Color::srgb(ACCENT), Color::srgba(0x4f8cff24), Color::srgb(ACCENT))
    } else if s.checking {
        (format!("{spin} Checking…"), Color::srgb(ACCENT), Color::srgba(0x4f8cff24), Color::srgb(ACCENT))
    } else if failed {
        let lbl = if fails > 0 { format!("✗ {fails} failed") } else { "✗ Load failed".into() };
        (lbl, Color::srgb(FAIL), Color::srgba(0xe5484d26), Color::srgb(FAIL))
    } else if s.loading || !ready {
        (format!("{spin} Loading {done_steps}/5"), Color::srgb(ACCENT), Color::srgba(0x4f8cff24), Color::srgb(ACCENT))
    } else if warns > 0 {
        let lbl = if warns == 1 { "⚠ Ready · 1 warn".into() } else { format!("⚠ Ready · {warns} warns") };
        (lbl, Color::srgb(WARN), Color::srgba(0xf5a62324), Color::srgb(WARN))
    } else {
        ("✓ Ready".into(), Color::srgb(OK), Color::srgba(0x3dd68c24), Color::srgb(OK))
    };

    let header = row()
        .key("preflight-header")
        .w_full()
        .center_y()
        .justify_between()
        .gap(10.0 * u)
        .pl(18.0 * u + lay.sa_left)
        .pr(18.0 * u + lay.sa_right)
        .pt(14.0 * u + lay.sa_top)
        .pb(14.0 * u)
        .fill(Color::srgb(0x12141a))
        .border_sides([0.0, 0.0, 1.0, 0.0], Color::srgb(BORDER))
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(3.0 * u)
                .child(text("銀月 · Preflight Check").font(ts(18.0 * u, 650.0)).color(Color::srgb(TEXT)))
                .child(
                    text("Verify hardware, models & connections before entering avatar")
                        .font(ts(12.0 * u, 400.0))
                        .color(Color::srgb(MUTED))
                        .wrap(),
                ),
        )
        .child(
            el().key("preflight-badge")
                .px(10.0 * u)
                .py(5.0 * u)
                .radius(999.0)
                .fill(badge_bg)
                .border(1.0, badge_border)
                .child(text(badge_text).font(ts(12.0 * u, 600.0)).color(badge_fg)),
        );

    // 3 Category summary tiles (clickable to filter)
    let summary_row = row()
        .key("preflight-summary")
        .w_full()
        .gap(8.0 * u)
        .pl(16.0 * u + lay.sa_left)
        .pr(16.0 * u + lay.sa_right)
        .pt(12.0 * u)
        .children(Category::ALL.into_iter().map(|cat| {
            let (ok, warn, fail) = prereq::category_counts(&s.checks, cat);
            let total = ok + warn + fail;
            let active = s.category_filter == Some(cat);
            let (icon, accent, sub): (&str, u32, String) = if total == 0 && s.checking {
                (spin, ACCENT, "Checking…".into())
            } else if fail > 0 {
                ("✗", FAIL, format!("{fail} fail · {ok} ok"))
            } else if warn > 0 {
                ("⚠", WARN, format!("{ok} ok · {warn} warn"))
            } else if total > 0 {
                ("✓", OK, format!("{ok}/{total} ok"))
            } else {
                ("○", MUTED, "Pending".into())
            };
            let tile_bg = if active { Color::srgb(0x1d2333) } else { Color::srgb(SURFACE) };
            let tile_border = if active {
                Color::srgb(ACCENT)
            } else if fail > 0 {
                Color::srgba(0xe5484d88)
            } else {
                Color::srgb(BORDER)
            };
            el().key(cat_key(cat))
                .role("button")
                .label(format!("Filter {}", cat.label()))
                .focusable(true)
                .press_on_return()
                .cursor(Cursor::Pointer)
                .grow(1.0)
                .min_w(0.0)
                .px(10.0 * u)
                .py(9.0 * u)
                .radius(10.0 * u)
                .fill(tile_bg)
                .hover_fill(tile_bg.brightness(1.12))
                .press_fill(tile_bg.brightness(0.94))
                .border(1.0, tile_border)
                .on_press(move |v: &mut View, tx: &mut Tx| v.toggle_category(cat, tx))
                .child(
                    col()
                        .w_full()
                        .gap(3.0 * u)
                        .child(
                            row()
                                .w_full()
                                .center_y()
                                .gap(6.0 * u)
                                .child(text(icon).font(ts(13.0 * u, 600.0)).color(Color::srgb(accent)))
                                .child(text(cat.short_label()).font(ts(13.0 * u, 600.0)).color(Color::srgb(TEXT)).truncate()),
                        )
                        .child(text(sub).font(ts(11.5 * u, 450.0)).color(Color::srgb(if fail > 0 { 0xff9494 } else if warn > 0 { WARN } else { MUTED })).truncate()),
                )
        }));

    // Category cards inside scrollable body
    let visible_cats: Vec<Category> = match s.category_filter {
        Some(cat) => vec![cat],
        None => Category::ALL.to_vec(),
    };

    let category_cards = visible_cats.into_iter().map(|cat| {
        let items: Vec<&Check> = s.checks.iter().filter(|c| c.category == cat).collect();
        let (ok, warn, fail) = prereq::category_counts(&s.checks, cat);
        let (sec_status, sec_color) = if items.is_empty() && s.checking {
            (format!("{spin} Checking…"), ACCENT)
        } else if fail > 0 {
            (format!("{fail} failed"), FAIL)
        } else if warn > 0 {
            (format!("{ok} ok · {warn} warn"), WARN)
        } else if !items.is_empty() {
            ("All passed".into(), OK)
        } else {
            ("Waiting…".into(), MUTED)
        };
        let card_border = if fail > 0 { Color::srgba(0xe5484d88) } else { Color::srgb(BORDER) };

        let rows: Vec<El> = if items.is_empty() {
            vec![row()
                .w_full()
                .center_y()
                .gap(8.0 * u)
                .child(text(if s.checking { spin } else { "○" }).w(16.0 * u).font(ts(13.0 * u, 400.0)).color(Color::srgb(if s.checking { ACCENT } else { MUTED })))
                .child(text(if s.checking { "Running diagnostics…" } else { "No checks reported" }).font(ts(12.5 * u, 400.0)).color(Color::srgb(MUTED)))]
        } else {
            items
                .into_iter()
                .map(|c| {
                    let (icon, color) = match c.status {
                        Status::Ok => ("✓", OK),
                        Status::Warn => ("⚠", WARN),
                        Status::Fail => ("✗", FAIL),
                    };
                    let hint_color = if c.status == Status::Fail { 0xff9494 } else { WARN };
                    col()
                        .w_full()
                        .gap(2.0 * u)
                        .child(
                            row()
                                .w_full()
                                .items_start()
                                .gap(8.0 * u)
                                .child(text(icon).w(16.0 * u).font(ts(13.0 * u, 600.0)).color(Color::srgb(color)))
                                .child(text(c.name).w(116.0 * u).font(ts(12.5 * u, 600.0)).color(Color::srgb(TEXT)))
                                .child(text(c.detail.as_str()).font(ts(12.5 * u, 400.0)).color(Color::srgb(TEXT_SUB)).grow(1.0).min_w(0.0).wrap()),
                        )
                        .children(c.hint.as_ref().filter(|_| c.status != Status::Ok).map(|h| {
                            text(h.as_str())
                                .pl(24.0 * u)
                                .w_full()
                                .font(ts(11.5 * u, 400.0))
                                .color(Color::srgb(hint_color))
                                .wrap()
                        }))
                })
                .collect()
        };

        col()
            .key(format!("section-{}", cat_key(cat)))
            .w_full()
            .gap(7.0 * u)
            .padding(12.0 * u)
            .radius(12.0 * u)
            .fill(Color::srgb(SURFACE))
            .border(1.0, card_border)
            .child(
                row()
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(text(cat.label().to_uppercase()).font(ts(11.0 * u, 650.0)).color(Color::srgb(MUTED)))
                    .child(text(sec_status).font(ts(11.5 * u, 600.0)).color(Color::srgb(sec_color))),
            )
            .children(rows)
    });

    // Engine startup card: expanded at the top while models are loading or on error;
    // compact green summary card at the bottom once all 5/5 engines are ready.
    let show_engine = (checks_ok || s.load_err.is_some()) && s.category_filter.is_none();
    let engine_top = show_engine && (!ready || s.load_err.is_some());
    let make_engine_card = || {
        let frac = if ready {
            1.0
        } else {
            (done_steps as f32 / Step::ALL.len() as f32).max(if s.loading { 0.08 } else { 0.0 })
        };
        let bar_color = if s.load_err.is_some() {
            FAIL
        } else if ready {
            OK
        } else {
            ACCENT
        };
        let (eng_status, eng_color) = if s.load_err.is_some() {
            ("Failed".into(), FAIL)
        } else if ready {
            ("5/5 ready".into(), OK)
        } else {
            (format!("{done_steps}/5 ready"), ACCENT)
        };
        let mut card = col()
            .key("section-engine")
            .w_full()
            .gap(7.0 * u)
            .padding(12.0 * u)
            .radius(12.0 * u)
            .fill(Color::srgb(SURFACE))
            .border(1.0, if s.load_err.is_some() { Color::srgb(FAIL) } else { Color::srgb(BORDER) })
            .child(
                row()
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(text("ENGINE STARTUP").font(ts(11.0 * u, 650.0)).color(Color::srgb(MUTED)))
                    .child(text(eng_status).font(ts(11.5 * u, 600.0)).color(Color::srgb(eng_color))),
            )
            .child(
                el().w_full()
                    .h(5.0 * u)
                    .radius(999.0)
                    .fill(Color::srgb(0x232732))
                    .clip_rounded(999.0)
                    .children((frac > 0.0).then(|| el().w_frac(frac).h_full().radius(999.0).fill(Color::srgb(bar_color)))),
            );
        if ready && s.load_err.is_none() {
            card = card.child(
                text("✓ Avatar  ·  ✓ Voice / TTS  ·  ✓ Lip-sync  ·  ✓ ASR  ·  ✓ LLM")
                    .w_full()
                    .font(ts(12.0 * u, 450.0))
                    .color(Color::srgb(TEXT_SUB))
                    .wrap(),
            );
        } else {
            card = card.children(Step::ALL.into_iter().map(|step| {
                let (icon, color, detail): (&str, u32, String) = match &s.steps[step as usize] {
                    StepState::Pending => ("○", MUTED, "Waiting…".into()),
                    StepState::Running(msg) => (spin, ACCENT, msg.clone()),
                    StepState::Done(msg) => ("✓", OK, msg.clone()),
                    StepState::Failed(msg) => ("✗", FAIL, msg.clone()),
                };
                row()
                    .w_full()
                    .items_start()
                    .gap(8.0 * u)
                    .child(text(icon).w(16.0 * u).font(ts(13.0 * u, 600.0)).color(Color::srgb(color)))
                    .child(text(step.label()).w(116.0 * u).font(ts(12.5 * u, 600.0)).color(Color::srgb(TEXT)))
                    .child(text(detail).font(ts(12.5 * u, 400.0)).color(Color::srgb(TEXT_SUB)).grow(1.0).min_w(0.0).wrap())
            }));
        }
        card
    };

    let err_banner = s.load_err.as_ref().map(|e| {
        el().key("preflight-error")
            .w_full()
            .padding(12.0 * u)
            .radius(10.0 * u)
            .fill(Color::srgba(0xe5484d26))
            .border(1.0, Color::srgb(FAIL))
            .child(text(e.as_str()).w_full().font(ts(12.5 * u, 400.0)).color(Color::srgb(0xffb4b4)).wrap())
    });

    let download_card = (s.downloading || s.download_err.is_some() || missing_mb > 0).then(|| {
        let (title_right, frac, detail) = if let Some(p) = &s.download_progress {
            let f = p
                .bytes_total
                .filter(|&t| t > 0)
                .map_or(0.08, |t| (p.bytes_done as f32 / t as f32).clamp(0.04, 1.0));
            let mb_done = p.bytes_done as f64 / (1024.0 * 1024.0);
            let sub = match p.bytes_total {
                Some(t) => format!("{} ({}/{}) · {:.1} / {:.1} MB", p.label, p.file_idx, p.total_files, mb_done, t as f64 / (1024.0 * 1024.0)),
                None => format!("{} ({}/{}) · {:.1} MB", p.label, p.file_idx, p.total_files, mb_done),
            };
            (format!("{spin} {}/{}", p.file_idx, p.total_files), f, sub)
        } else if s.downloading {
            (format!("{spin} Connecting…"), 0.06, "Connecting to Hugging Face…".into())
        } else if let Some(e) = &s.download_err {
            ("Download failed".into(), 0.0, e.clone())
        } else {
            (format!("~{missing_mb} MB"), 0.0, "One-time Wi-Fi download to Documents/models/ (100% offline afterwards)".into())
        };
        let mut card = col()
            .key("ios-download-card")
            .w_full()
            .gap(8.0 * u)
            .padding(12.0 * u)
            .radius(12.0 * u)
            .fill(Color::srgb(0x161d2e))
            .border(1.0, Color::srgb(if s.download_err.is_some() { FAIL } else { ACCENT }))
            .child(
                row()
                    .w_full()
                    .center_y()
                    .justify_between()
                    .child(text("OFFLINE AI MODELS").font(ts(11.0 * u, 650.0)).color(Color::srgb(ACCENT)))
                    .child(text(title_right).font(ts(11.5 * u, 600.0)).color(Color::srgb(if s.download_err.is_some() { FAIL } else { TEXT }))),
            )
            .child(text(detail).w_full().font(ts(12.5 * u, 400.0)).color(Color::srgb(TEXT_SUB)).wrap());
        if s.downloading {
            card = card.child(
                el().w_full()
                    .h(6.0 * u)
                    .radius(999.0)
                    .fill(Color::srgb(0x232732))
                    .clip_rounded(999.0)
                    .child(el().w_frac(frac).h_full().radius(999.0).fill(Color::srgb(ACCENT))),
            );
        } else {
            card = card.child(
                el().key("download-models")
                    .role("button")
                    .label("Download offline AI models")
                    .focusable(true)
                    .press_on_return()
                    .cursor(Cursor::Pointer)
                    .center()
                    .w_full()
                    .h(44.0 * u)
                    .radius(10.0 * u)
                    .fill(Color::srgb(ACCENT))
                    .hover_fill(Color::srgb(ACCENT).brightness(1.08))
                    .press_fill(Color::srgb(ACCENT).brightness(0.92))
                    .on_press(|v: &mut View, tx: &mut Tx| v.start_ios_model_download(tx))
                    .child(
                        text(format!("↓ Download Offline Models (~{missing_mb} MB)"))
                            .font(ts(14.0 * u, 650.0))
                            .color(Color::WHITE),
                    ),
            );
        }
        card
    });

    let body = col()
        .key("preflight-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .shrink()
        .scroll(ScrollSpec { stick_bottom: false })
        .pl(16.0 * u + lay.sa_left)
        .pr(16.0 * u + lay.sa_right)
        .py(12.0 * u)
        .gap(10.0 * u)
        .children(download_card)
        .children(engine_top.then(&make_engine_card))
        .children(err_banner)
        .children(category_cards)
        .children((show_engine && !engine_top).then(&make_engine_card));

    // Footer action bar: Re-check + Enter Avatar
    let recheck_enabled = !s.checking && !s.loading && !s.downloading;
    let recheck_primary = recheck_enabled && failed && missing_mb == 0;
    let recheck_bg = if !recheck_enabled {
        Color::srgb(DISABLED)
    } else if recheck_primary {
        Color::srgb(ACCENT)
    } else {
        Color::srgb(PANEL)
    };
    let recheck_fg = if !recheck_enabled {
        Color::srgb(MUTED)
    } else if recheck_primary {
        Color::WHITE
    } else {
        Color::srgb(TEXT)
    };
    let recheck_label = if s.checking { "Checking…" } else { "↻ Re-check" };

    let recheck_btn = el()
        .key("recheck")
        .role("button")
        .label("Re-check prerequisites")
        .focusable(recheck_enabled)
        .disabled(!recheck_enabled)
        .press_on_return()
        .cursor(if recheck_enabled { Cursor::Pointer } else { Cursor::Default })
        .center()
        .h(46.0 * u)
        .px(16.0 * u)
        .radius(10.0 * u)
        .fill(recheck_bg)
        .hover_fill(if recheck_enabled { recheck_bg.brightness(1.12) } else { recheck_bg })
        .press_fill(if recheck_enabled { recheck_bg.brightness(0.92) } else { recheck_bg })
        .border(1.0, if recheck_primary { Color::srgb(ACCENT) } else { Color::srgb(0x363b48) })
        .on_press(|v: &mut View, tx: &mut Tx| v.recheck(tx))
        .child(text(recheck_label).font(ts(14.0 * u, 600.0)).color(recheck_fg));

    let enter_label: String = if s.downloading {
        "Downloading models…".into()
    } else if s.checking {
        "Checking system…".into()
    } else if failed {
        "Fix issues above".into()
    } else if !ready {
        format!("Loading models ({done_steps}/5)…")
    } else if s.entered_once {
        "Back to 銀月 →".into()
    } else {
        "Enter 銀月 →".into()
    };
    let enter_bg = if can_enter { Color::srgb(ACCENT) } else { Color::srgb(DISABLED) };

    let enter_btn = el()
        .key("enter-avatar")
        .role("button")
        .label(enter_label.clone())
        .focusable(can_enter)
        .disabled(!can_enter)
        .press_on_return()
        .cursor(if can_enter { Cursor::Pointer } else { Cursor::Default })
        .center()
        .grow(1.0)
        .h(46.0 * u)
        .px(18.0 * u)
        .radius(10.0 * u)
        .fill(enter_bg)
        .hover_fill(if can_enter { enter_bg.brightness(1.08) } else { enter_bg })
        .press_fill(if can_enter { enter_bg.brightness(0.92) } else { enter_bg })
        .on_press(|v: &mut View, tx: &mut Tx| v.enter_avatar(tx))
        .child(text(enter_label).font(ts(15.0 * u, 650.0)).color(if can_enter { Color::WHITE } else { Color::srgb(MUTED) }));

    let footer = row()
        .key("preflight-footer")
        .w_full()
        .center_y()
        .gap(10.0 * u)
        .pl(16.0 * u + lay.sa_left)
        .pr(16.0 * u + lay.sa_right)
        .pt(12.0 * u)
        .pb(12.0 * u + lay.bottom_inset())
        .fill(Color::srgb(0x12141a))
        .border_sides([1.0, 0.0, 0.0, 0.0], Color::srgb(BORDER))
        .child(recheck_btn)
        .child(enter_btn);

    col()
        .key("preflight-screen")
        .w_full()
        .h_full()
        .fill(Color::srgb(BG))
        .child(header)
        .child(summary_row)
        .child(body)
        .child(footer)
}

fn action_button(key: &'static str, label: &'static str, bg: u32, ready: bool, u: f32) -> El {
    let fill = Color::srgb(bg);
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .press_on_return()
        .cursor(Cursor::Pointer)
        .center()
        .h((56.0 * u).max(46.0))
        .px(18.0 * u)
        .radius(10.0 * u)
        .fill(fill)
        .hover_fill(if ready { fill.brightness(1.08) } else { fill })
        .press_fill(if ready { fill.brightness(0.92) } else { fill })
        .child(text(label).font(ts(18.0 * u, 500.0)).color(if ready { Color::WHITE } else { Color::srgb(MUTED) }))
}

fn chat_bubbles(msgs: &[(bool, String)], limit: usize, u: f32) -> Vec<El> {
    msgs.iter()
        .rev()
        .take(limit)
        .rev()
        .enumerate()
        .map(|(idx, (user, msg))| {
            let (bg, fg) = if *user {
                (Color::srgba(0x4f8cffe6), Color::WHITE)
            } else {
                (Color::srgba(0x181a20e6), Color::srgb(TEXT))
            };
            let bubble = el()
                .key(format!("msg-{idx}"))
                .shrink()
                .max_w_frac(0.86)
                .px(12.0 * u)
                .py(8.0 * u)
                .radius(12.0 * u)
                .fill(bg)
                .child(
                    text(msg.as_str())
                        .font(ts(17.0 * u, 400.0))
                        .color(fg)
                        .wrap()
                        .shrink()
                        .max_w_full(),
                );
            let r = row().w_full();
            if *user {
                r.justify_end().child(bubble)
            } else {
                r.justify_start().child(bubble)
            }
        })
        .collect()
}

fn avatar_screen(s: &View, lay: Layout) -> El {
    let u = lay.u;
    let ready = s.is_ready();
    let rec = s.mic.rec.load(Ordering::Relaxed);
    let hf = s.mic.hands_free.load(Ordering::Relaxed);
    let warns = s.report.as_ref().map_or(0, Report::warnings);

    let avatar_el = s.frame_size.and_then(|(fw, fh)| {
        (fw > 0 && fh > 0).then(|| {
            el().key("avatar")
                .aspect_fit(fw as f32 / fh as f32)
                .pixels(&s.avatar_pixels)
        })
    });

    let (pill_label, pill_fg, pill_bg, pill_border) = if warns > 0 {
        let l = if warns == 1 { "⚠ 1 warning".to_string() } else { format!("⚠ {warns} warnings") };
        (l, Color::srgb(WARN), Color::srgba(0xf5a62326), Color::srgb(WARN))
    } else {
        ("✓ Preflight".to_string(), Color::srgb(MUTED), Color::srgb(PANEL), Color::srgb(BORDER))
    };

    let preflight_pill = el()
        .key("preflight-btn")
        .role("button")
        .label("Open system preflight check")
        .focusable(true)
        .press_on_return()
        .cursor(Cursor::Pointer)
        .px(9.0 * u)
        .py(3.0 * u)
        .radius(999.0)
        .fill(pill_bg)
        .hover_fill(pill_bg.brightness(1.15))
        .border(1.0, pill_border)
        .on_press(|v: &mut View, tx: &mut Tx| v.open_preflight(tx))
        .child(text(pill_label).font(ts(12.0 * u, 500.0)).color(pill_fg));

    let send_bg = if ready { ACCENT } else { DISABLED };
    let mic_bg = if !ready { DISABLED } else if rec { REC } else { ACCENT };
    let hf_bg = if !ready { DISABLED } else if hf { REC } else { PANEL };

    let input_h = (52.0 * u).max(44.0);
    let input_field = text_input(&s.input, ts(17.0 * u, 400.0))
        .key("chat-input")
        .label("Message")
        .single_line()
        .align_y(Align::Center)
        .placeholder("…or type a message", Color::srgb(TEXT).alpha(0.4))
        .color(Color::srgb(TEXT))
        .caret(Color::srgb(ACCENT), Color::srgba(0x4f8cff55))
        .grow(1.0)
        .h(input_h)
        .px(14.0 * u)
        .radius(10.0 * u)
        .fill(Color::srgb(PANEL))
        .border(1.0, Color::srgb(0x333333))
        .focus_border(Color::srgb(ACCENT))
        .on_edit(|v: &mut View| &mut v.input)
        .on_submit(|v: &mut View, tx: &mut Tx| v.submit_input(tx));

    let send_btn = action_button("send", "Send", send_bg, ready, u)
        .h(input_h)
        .on_press(|v: &mut View, tx: &mut Tx| v.submit_input(tx));

    let mic_btn = action_button("mic", "Hold to talk", mic_bg, ready, u)
        .grow(1.0)
        .on_press(|_: &mut View| {})
        .on_pressing_change(|v: &mut View, pressing: bool, tx: &mut Tx| {
            if pressing {
                v.mic_down(tx);
            } else {
                v.mic_up(tx);
            }
        });

    let hf_btn = action_button("hf", "Hands-free", hf_bg, ready, u)
        .border(1.0, Color::srgb(if ready && hf { REC } else { 0x333333 }))
        .on_press(|v: &mut View, tx: &mut Tx| v.toggle_hands_free(tx));

    // iPhone Duo / Foldable dual-pane layout: full-height 銀月 on left pane, dedicated transcript + controls on right pane
    if let Some((left_w, hinge_gap)) = lay.dual_pane {
        let stage = col()
            .key("stage")
            .w(left_w)
            .h_full()
            .pt(lay.sa_top)
            .pl(lay.sa_left)
            .items_center()
            .justify_end()
            .clip_rounded(0.0)
            .gradient(Color::srgb(0x2b3550), Color::srgb(0x12151d))
            .children(avatar_el);

        let hinge = el()
            .key("duo-hinge")
            .w(hinge_gap)
            .h_full()
            .fill(Color::srgb(0x0a0b0e));

        let status_bar = row()
            .key("status-bar")
            .w_full()
            .center_y()
            .justify_between()
            .gap(8.0 * u)
            .pl(14.0 * u)
            .pr(14.0 * u + lay.sa_right)
            .pt(12.0 * u + lay.sa_top)
            .pb(10.0 * u)
            .fill(Color::srgb(0x12141a))
            .border_sides([0.0, 0.0, 1.0, 0.0], Color::srgb(BORDER))
            .child(
                col()
                    .grow(1.0)
                    .min_w(0.0)
                    .gap(2.0 * u)
                    .child(text("銀月 · Offline Companion").font(ts(15.0 * u, 650.0)).color(Color::srgb(TEXT)))
                    .child(
                        text(if s.status.is_empty() { "Ready · Hold to talk or type" } else { s.status.as_str() })
                            .key("status-text")
                            .font(ts(12.5 * u, 400.0))
                            .color(Color::srgb(MUTED))
                            .truncate(),
                    ),
            )
            .child(preflight_pill);

        let chat_pane = col()
            .key("chat")
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .shrink()
            .scroll(ScrollSpec { stick_bottom: true })
            .gap(8.0 * u)
            .pl(14.0 * u)
            .pr(14.0 * u + lay.sa_right)
            .py(12.0 * u)
            .children(chat_bubbles(&s.msgs, 24, u));

        let controls = col()
            .key("controls")
            .w_full()
            .gap(8.0 * u)
            .pl(12.0 * u)
            .pr(12.0 * u + lay.sa_right)
            .pt(10.0 * u)
            .pb(12.0 * u + lay.bottom_inset())
            .fill(Color::srgb(0x12141a))
            .border_sides([1.0, 0.0, 0.0, 0.0], Color::srgb(BORDER))
            .child(row().w_full().gap(8.0 * u).center_y().child(input_field).child(send_btn))
            .child(row().w_full().gap(8.0 * u).center_y().child(mic_btn).child(hf_btn));

        let right_pane = col()
            .key("duo-right")
            .grow(1.0)
            .min_w(0.0)
            .h_full()
            .fill(Color::srgb(BG))
            .child(status_bar)
            .child(chat_pane)
            .child(controls);

        return row()
            .key("avatar-screen")
            .w_full()
            .h_full()
            .fill(Color::srgb(BG))
            .child(
                row()
                    .key("duo-split")
                    .w_full()
                    .h_full()
                    .child(stage)
                    .child(hinge)
                    .child(right_pane),
            );
    }

    // Portrait layout (iPhone 15 Pro Max / Desktop / Kiosk)
    let chat_overlay = col()
        .key("chat")
        .pin(Some(0.0), None, Some(0.0), Some(0.0))
        .gap(6.0 * u)
        .pl(12.0 * u + lay.sa_left)
        .pr(12.0 * u + lay.sa_right)
        .py(12.0 * u)
        .children(chat_bubbles(&s.msgs, 4, u));

    let stage = col()
        .key("stage")
        .grow(1.0)
        .min_h(0.0)
        .w_full()
        .pt(lay.sa_top)
        .items_center()
        .justify_end()
        .clip_rounded(0.0)
        .gradient(Color::srgb(0x2b3550), Color::srgb(0x12151d))
        .children(avatar_el)
        .child(chat_overlay);

    let status_bar = row()
        .key("status-bar")
        .w_full()
        .center_y()
        .justify_between()
        .gap(8.0 * u)
        .pl(16.0 * u + lay.sa_left)
        .pr(16.0 * u + lay.sa_right)
        .pt(6.0 * u)
        .min_h(24.0 * u)
        .child(
            text(s.status.as_str())
                .key("status-text")
                .font(ts(14.0 * u, 400.0))
                .color(Color::srgb(MUTED))
                .grow(1.0)
                .min_w(0.0)
                .truncate(),
        )
        .child(preflight_pill);

    let controls = col()
        .key("controls")
        .w_full()
        .gap(8.0 * u)
        .pl(12.0 * u + lay.sa_left)
        .pr(12.0 * u + lay.sa_right)
        .pt(10.0 * u)
        .pb(12.0 * u + lay.bottom_inset())
        .child(row().w_full().gap(8.0 * u).center_y().child(input_field).child(send_btn))
        .child(row().w_full().gap(8.0 * u).center_y().child(mic_btn).child(hf_btn));

    col()
        .key("avatar-screen")
        .w_full()
        .h_full()
        .fill(Color::srgb(BG))
        .child(stage)
        .child(status_bar)
        .child(controls)
}

fn compute_layout(vw: f32, vh: f32, safe_area: [f32; 4], kb: f32, features: &[rune::DisplayFeature]) -> Layout {
    let [sa_top, sa_right, sa_bottom, sa_left] = safe_area;
    // Detect vertical fold/hinge (iPhone Duo unfolded) or wide landscape tablet/foldable viewport.
    let vfold = features
        .iter()
        .find(|f| f.orientation == DisplayFeatureOrientation::Vertical && f.bounds[0] >= 220.0 && vw - (f.bounds[0] + f.bounds[2]) >= 260.0);
    let dual_pane = if let Some(f) = vfold {
        Some((f.bounds[0], f.bounds[2].max(12.0)))
    } else if vw >= 680.0 && vw > vh * 1.05 {
        Some(((vw * 0.48).round(), 1.0))
    } else {
        None
    };
    let pane_w = dual_pane.map_or(vw, |(lw, hg)| (vw - lw - hg).max(320.0));
    let u = if pane_w < 500.0 {
        (pane_w / 500.0).clamp(0.84, 1.0)
    } else {
        (pane_w / 600.0).clamp(1.0, 2.0)
    };
    Layout { u, sa_top, sa_right, sa_bottom, sa_left, kb, dual_pane }
}

fn view(s: &View, cx: &mut Cx<View>) -> El {
    let (vw, vh) = cx.window_size();
    if s.target_h.load(Ordering::Relaxed) == 0 && vh > 0.0 {
        // Pre-warm avatar scaling to window device height even while on Preflight so entering Avatar is instant.
        // Cap to 520 px on iOS so 126 decoded RGBA frames stay ~55 MB within 8 GB iPhone jetsam limits.
        let h = (vh * cx.env().scale).round() as u32;
        let clamped = if cfg!(target_os = "ios") { h.clamp(256, 520) } else { h.max(256) };
        s.target_h.store(clamped, Ordering::Relaxed);
    }
    cx.foreground(Color::srgb(TEXT));
    cx.press_cursor(Cursor::Pointer);

    let lay = compute_layout(vw, vh, cx.safe_area(), cx.keyboard_inset(), cx.display_features());
    match s.screen {
        Screen::Preflight => preflight_screen(s, lay),
        Screen::Avatar => avatar_screen(s, lay),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prereq::{Category, Check, Devices};
    use rune::{Env, Key, KeyEvent, Mods};

    fn dummy_report(audio_status: Status, model_status: Status, conn_status: Status) -> Report {
        Report {
            checks: vec![
                Check {
                    category: Category::Hardware,
                    name: "OpenVINO",
                    status: Status::Ok,
                    detail: "[CPU, GPU, NPU] -> wav2lip=NPU, llm=GPU, asr=CPU".into(),
                    hint: None,
                },
                Check {
                    category: Category::Hardware,
                    name: "System RAM",
                    status: Status::Ok,
                    detail: "30.7 GB".into(),
                    hint: None,
                },
                Check {
                    category: Category::Hardware,
                    name: "Audio input",
                    status: audio_status,
                    detail: if audio_status == Status::Ok { "Default Mic".into() } else { "no microphone found; voice input disabled".into() },
                    hint: (audio_status != Status::Ok).then(|| "Connect a microphone or type messages instead".into()),
                },
                Check {
                    category: Category::Models,
                    name: "Wav2Lip model",
                    status: model_status,
                    detail: if model_status == Status::Ok { "models/wav2lip_gan.xml".into() } else { "missing models/wav2lip_gan.xml, models/wav2lip_gan.bin".into() },
                    hint: (model_status != Status::Ok).then(|| "Run ./deploy/fetch.sh or set W2L_MODEL".into()),
                },
                Check {
                    category: Category::Models,
                    name: "LLM model",
                    status: Status::Ok,
                    detail: "models/Qwen3-1.7B-int4-ov".into(),
                    hint: None,
                },
                Check {
                    category: Category::Connections,
                    name: if conn_status == Status::Ok { "Web kiosk port" } else { "LLM endpoint" },
                    status: conn_status,
                    detail: if conn_status == Status::Ok {
                        "http://192.168.1.10:8090 available".into()
                    } else {
                        "127.0.0.1:8080 unreachable (Connection refused)".into()
                    },
                    hint: (conn_status != Status::Ok).then(|| "Start the service at http://127.0.0.1:8080 or unset LLM_URL".into()),
                },
                Check {
                    category: Category::Connections,
                    name: "Offline mode",
                    status: Status::Ok,
                    detail: "100% local in-process (no internet required)".into(),
                    hint: None,
                },
            ],
            devices: Devices {
                available: vec!["CPU".into(), "GPU".into(), "NPU".into()],
                ov: "NPU".into(),
                llm: "GPU".into(),
                asr: "CPU".into(),
                sr: None,
                cache_dir: None,
            },
        }
    }

    fn make_test_view(report: Option<Report>, screen: Screen, ready: bool) -> (View, tokio::runtime::Runtime, Option<tokio::sync::mpsc::Receiver<ChatMsg>>) {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (ev_tx, ev_rx) = EvTx::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let loader = LoaderHandle { tx: ev_tx.clone(), stop: stop.clone() };
        let (send, recv) = if ready {
            let (tx, rx) = tokio::sync::mpsc::channel(16);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        let mic = Arc::new(MicState::new(ev_tx.clone()));
        mic.paused.store(screen != Screen::Avatar || !ready, Ordering::Relaxed);
        let checks = report.as_ref().map_or_else(Vec::new, |r| r.checks.clone());
        let checking = report.is_none();
        let ok = report.as_ref().is_some_and(Report::ok);
        let mut steps = default_steps(None);
        if ready {
            steps = [
                StepState::Done("58 frames".into()),
                StepState::Done("Voice ready (CPU)".into()),
                StepState::Done("Lip-sync ready (NPU)".into()),
                StepState::Done("ASR ready (SenseVoiceSmall, CPU)".into()),
                StepState::Done("LLM ready (GPU)".into()),
            ];
        }
        let mut v = View {
            screen,
            kiosk: false,
            entered_once: screen == Screen::Avatar,
            checking,
            checks,
            category_filter: None,
            web_serving: Arc::new(AtomicBool::new(false)),
            avatar_pixels: Pixels::new(),
            frame_size: None,
            msgs: Vec::new(),
            bot_open: false,
            status: String::new(),
            busy: false,
            speaking: false,
            turn: 0,
            input: TextEdit::default(),
            send,
            mic,
            has_mic: true,
            target_h: Arc::new(AtomicU32::new(0)),
            stop,
            player: Arc::new(stream::Player::default()),
            speaker_queue: None,
            ev_tx,
            ev_rx,
            loader,
            rt: rt.handle().clone(),
            start_fn: Arc::new(|_, _, _, _, _| {}),
            report,
            avatar_path: "assets/fox9.json".into(),
            avatar: None,
            media_started: false,
            steps,
            loading: !checking && ok && !ready,
            load_err: None,
            downloading: false,
            download_progress: None,
            download_err: None,
            spinner: 0,
            last_spin: -1.0,
        };
        if !ready {
            v.update_loading_status();
        }
        (v, rt, recv)
    }

    #[test]
    fn frame_paste_keeps_rgba_and_preserves_alpha() {
        let mut base = RgbaImage::new(10, 10);
        for p in base.pixels_mut() {
            *p = image::Rgba([10, 20, 30, 177]); // RGBA with alpha=177
        }
        let frames = Frames { base: vec![base], k: 1.0, left: 2, has_alpha: true };
        let patch = Patch { x: 4, y: 3, img: image::RgbImage::from_pixel(4, 3, image::Rgb([200, 100, 50])) };
        let mut raw = Vec::new();
        let (w, h) = frames.write_frame(0, Some(&patch), &mut raw);
        let out = RgbaImage::from_raw(w, h, raw).unwrap();
        // Inside patch: x = (4 - 2)..(4 - 2 + 4) = 2..6, y = 3..6 -> RGB=(200, 100, 50), alpha preserved (177)
        assert_eq!(out.get_pixel(2, 3).0, [200, 100, 50, 177]);
        assert_eq!(out.get_pixel(5, 5).0, [200, 100, 50, 177]);
        // Outside patch: unchanged
        assert_eq!(out.get_pixel(1, 3).0, [10, 20, 30, 177]);
        assert_eq!(out.get_pixel(6, 5).0, [10, 20, 30, 177]);
    }

    #[test]
    fn preflight_first_screen_filters_and_enters_avatar_headlessly() {
        // Launch starts in checking state on Screen::Preflight before any report arrives
        let (v, _rt_tok, _) = make_test_view(None, Screen::Preflight, false);
        let loader = v.loader.clone();
        let mut rt = build_app(v, false).headless_runtime((540.0, 860.0), Env::new(true, 1.0));
        rt.frame(0.0);
        assert!(rt.find("preflight-screen").is_some(), "starts on Preflight first screen");
        assert!(rt.find("avatar-screen").is_none(), "avatar screen hidden until entered");
        assert!(rt.state.target_h.load(Ordering::Relaxed) >= 256, "target_h pre-warmed on frame 1");

        // Stream checks + report -> enters loading state
        let rep = dummy_report(Status::Warn, Status::Ok, Status::Ok);
        for c in &rep.checks {
            loader.check(c.clone());
        }
        loader.report(rep);
        loader.step(Step::Llm, StepState::Running("Loading language model (GPU)…".into()));
        rt.frame(0.15);
        assert_eq!(rt.state.spinner, 1, "spinner advances after 120 ms");
        assert!(!rt.state.can_enter(), "cannot enter avatar while models are still loading");
        assert!(rt.find("section-cat-hardware").is_some());
        assert!(rt.find("section-cat-models").is_some());
        assert!(rt.find("section-cat-connections").is_some());

        // Clicking Hardware summary tile filters to Hardware only; clicking again shows all 3
        let (hx, hy) = rt.find("cat-hardware").expect("hardware tile present");
        rt.pointer_down(hx, hy);
        rt.pointer_up(hx, hy);
        rt.frame(0.18);
        assert_eq!(rt.state.category_filter, Some(Category::Hardware));
        assert!(rt.find("section-cat-hardware").is_some());
        assert!(rt.find("section-cat-models").is_none());
        rt.pointer_down(hx, hy);
        rt.pointer_up(hx, hy);
        rt.frame(0.20);
        assert_eq!(rt.state.category_filter, None);
        assert!(rt.find("section-cat-models").is_some());

        // Clicking Enter before ready stays on Preflight
        let (ex, ey) = rt.find("enter-avatar").expect("enter button present");
        rt.pointer_down(ex, ey);
        rt.pointer_up(ex, ey);
        rt.frame(0.22);
        assert_eq!(rt.state.screen, Screen::Preflight);

        // Once models are ready, clicking Enter transitions to Avatar screen
        rt.update(|s, _| {
            let (tx, _rx) = tokio::sync::mpsc::channel(4);
            s.send = Some(tx);
            s.loading = false;
            for st in &mut s.steps {
                *st = StepState::Done("Ready".into());
            }
        });
        rt.frame(0.25);
        assert!(rt.state.can_enter());
        let (ex, ey) = rt.find("enter-avatar").expect("enter button enabled");
        rt.pointer_down(ex, ey);
        rt.pointer_up(ex, ey);
        rt.frame(0.28);
        assert_eq!(rt.state.screen, Screen::Avatar);
        assert!(rt.find("avatar-screen").is_some(), "entered Avatar screen");
        assert!(!rt.state.mic.paused.load(Ordering::Relaxed), "mic unpaused on Avatar screen");

        // Clicking the status bar preflight pill returns to Preflight and pauses hands-free mic
        let (px, py) = rt.find("preflight-btn").expect("preflight pill visible on Avatar screen");
        rt.pointer_down(px, py);
        rt.pointer_up(px, py);
        rt.frame(0.32);
        assert_eq!(rt.state.screen, Screen::Preflight);
        assert!(rt.state.mic.paused.load(Ordering::Relaxed), "mic paused while viewing Preflight");
    }

    #[test]
    fn preflight_blocks_entry_on_failed_model_or_connection() {
        let rep = dummy_report(Status::Ok, Status::Fail, Status::Fail);
        let (v, _rt_tok, _) = make_test_view(Some(rep), Screen::Preflight, false);
        let mut rt = build_app(v, false).headless_runtime((540.0, 860.0), Env::new(true, 1.0));
        rt.frame(0.0);
        assert!(!rt.state.can_enter(), "failed checks block entry");
        assert!(rt.find("recheck").is_some(), "Re-check button present on failure");
        let (ex, ey) = rt.find("enter-avatar").expect("enter button present");
        rt.pointer_down(ex, ey);
        rt.pointer_up(ex, ey);
        rt.frame(0.05);
        assert_eq!(rt.state.screen, Screen::Preflight, "clicking disabled Enter stays on Preflight");
    }

    #[test]
    fn chat_input_hold_to_talk_and_hands_free_work_headlessly() {
        let (v, _rt_tok, mut rx) = make_test_view(Some(dummy_report(Status::Ok, Status::Ok, Status::Ok)), Screen::Avatar, true);
        let mut rt = build_app(v, false).headless_runtime((540.0, 860.0), Env::new(true, 1.0));
        rt.frame(0.0);

        // Type Chinese text into chat-input and submit with Enter
        rt.update(|s, tx| {
            s.input.replace_text("你和韩立是什么关系？");
            tx.focus("chat-input", false);
        });
        rt.frame(0.02);
        rt.key(KeyEvent { key: Key::Enter, mods: Mods::default() });
        rt.frame(0.04);
        assert!(rt.state.input.text.is_empty(), "input cleared on submit");
        assert_eq!(rt.state.msgs.len(), 1);
        assert_eq!(rt.state.msgs[0], (true, "你和韩立是什么关系？".into()));
        let sent = rx.as_mut().unwrap().try_recv().expect("chat message sent");
        assert!(matches!(sent, ChatMsg::Text(t) if t.contains("你和韩立是什么关系？")));

        // Stream a bot reply back and verify bubble appears
        let turn = rt.state.turn;
        let _ = rt.state.ev_tx.send(Ev::Server(serde_json::json!({
            "type": "bot",
            "turn": turn,
            "text": "我与韩立是好友，也是青竹蜂云剑的器灵。"
        })));
        let _ = rt.state.ev_tx.send(Ev::Server(serde_json::json!({ "type": "done", "turn": turn })));
        rt.frame(0.06);
        assert!(!rt.state.busy);
        assert_eq!(rt.state.msgs.len(), 2);
        assert!(rt.find("msg-1").is_some());

        // Hold to talk: press down on mic, drag outside button, release -> stops recording
        let (mx, my) = rt.find("mic").expect("mic button present");
        rt.pointer_down(mx, my);
        rt.frame(0.08);
        assert!(rt.state.mic.rec.load(Ordering::Relaxed), "recording starts on pointer down");
        rt.pointer_move(10.0, 10.0);
        rt.pointer_up(10.0, 10.0);
        rt.frame(0.10);
        assert!(!rt.state.mic.rec.load(Ordering::Relaxed), "recording stops even when released outside button");

        // Hands-free toggle
        let (hx, hy) = rt.find("hf").expect("hands-free button present");
        rt.pointer_down(hx, hy);
        rt.pointer_up(hx, hy);
        rt.frame(0.12);
        assert!(rt.state.mic.hands_free.load(Ordering::Relaxed));
        assert_eq!(rt.state.status, "Hands-free: listening");
    }

    #[test]
    fn headless_offscreen_render_snapshots_and_frame_budget() {
        use rune::render::{write_png, Gpu, Offscreen, Renderer, OFFSCREEN_FORMAT};

        let Some(gpu) = Gpu::try_new(Gpu::instance(), None).ok() else {
            return; // bare CI host without Vulkan/Metal/DX12 adapter
        };
        let (w, h) = (540u32, 860u32);
        let scale = 1.0f32;

        // 1. Real system preflight report when all local models exist (or realistic passing fallback on bare CI)
        let report = if std::path::Path::new("assets/fox9.json").is_file() {
            let real = prereq::run("assets/fox9.json");
            if real.ok() { real } else { dummy_report(Status::Warn, Status::Ok, Status::Ok) }
        } else {
            dummy_report(Status::Warn, Status::Ok, Status::Ok)
        };
        let (mut v, _rt_tok, _) = make_test_view(Some(report.clone()), Screen::Preflight, true);

        let (fw, fh, rgba0) = if let Ok(av) = Avatar::load("assets/fox9.json") {
            let frames = Frames::new(&av, h).unwrap();
            let mut raw = Vec::new();
            let (fw, fh) = frames.write_frame(0, None, &mut raw);
            (fw, fh, raw)
        } else {
            let (fw, fh) = (256u32, 384u32);
            let mut raw = vec![0u8; (fw * fh * 4) as usize];
            for px in raw.chunks_exact_mut(4) {
                px.copy_from_slice(&[90, 140, 220, 255]);
            }
            (fw, fh, raw)
        };
        v.avatar_pixels.set(fw, fh, rgba0.clone());
        v.frame_size = Some((fw, fh));

        let pixels = v.avatar_pixels.clone();
        let mut rt = build_app(v, false).headless_runtime((w as f32, h as f32), Env::new(true, scale));
        let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
        let target = Offscreen::new(&gpu.device, w, h);

        // Snapshot 1: Preflight first screen (Ready — Hardware, Models & Assets, Connections + Enter 銀月)
        rt.frame(0.0);
        renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
        let preflight_ready_px = target.read(&gpu.device);
        assert_eq!(preflight_ready_px.len(), (w * h * 4) as usize);

        // Snapshot 2: Preflight first screen with failures (missing model + unreachable external endpoint)
        rt.update(|s, _| {
            let fail_rep = dummy_report(Status::Warn, Status::Fail, Status::Fail);
            s.checks = fail_rep.checks.clone();
            s.report = Some(fail_rep);
            s.send = None;
            s.loading = false;
        });
        rt.frame(0.10);
        renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
        let preflight_fail_px = target.read(&gpu.device);
        assert_ne!(preflight_ready_px, preflight_fail_px, "failure state updates preflight visuals");

        // Snapshot 3: Click Enter 銀月 -> Active Avatar screen with Chinese conversation
        rt.update(|s, tx| {
            let (ch_tx, _rx) = tokio::sync::mpsc::channel(4);
            s.checks = report.checks.clone();
            s.report = Some(report);
            s.send = Some(ch_tx);
            s.loading = false;
            s.enter_avatar(tx);
            s.status = "Speaking…".into();
            s.msgs.push((true, "你和韩立是什么关系？".into()));
            s.msgs.push((false, "我与韩立是好友，也是他的本命法宝青竹蜂云剑的器灵。".into()));
        });
        rt.frame(0.20);
        renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
        let chat_px = target.read(&gpu.device);
        assert_ne!(preflight_ready_px, chat_px, "entering avatar transitions screen");

        // Verify avatar is positioned horizontally centered and standing cleanly on the bottom of stage
        let stage_rect = rt.presented("stage").expect("stage presented").0;
        let avatar_rect = rt.presented("avatar").expect("avatar presented").0;
        let stage_bottom = stage_rect[1] + stage_rect[3];
        let avatar_bottom = avatar_rect[1] + avatar_rect[3];
        assert!((avatar_bottom - stage_bottom).abs() <= 2.0, "avatar stands on stage bottom: {avatar_rect:?} vs {stage_rect:?}");
        let stage_cx = stage_rect[0] + stage_rect[2] * 0.5;
        let avatar_cx = avatar_rect[0] + avatar_rect[2] * 0.5;
        assert!((avatar_cx - stage_cx).abs() <= 2.0, "avatar centered in stage: {avatar_rect:?} vs {stage_rect:?}");

        // Optional PNG export when RUNE_SNAP_DIR is set (for visual inspection)
        if let Ok(dir) = std::env::var("RUNE_SNAP_DIR") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            write_png(&dir.join("rune-preflight-ready.png"), w, h, &preflight_ready_px).unwrap();
            write_png(&dir.join("rune-preflight-fail.png"), w, h, &preflight_fail_px).unwrap();
            write_png(&dir.join("rune-avatar-chat.png"), w, h, &chat_px).unwrap();

            // Benchmark 60 streaming avatar frames via Pixels::replace (zero view rebuilds)
            let mut times_ms = Vec::with_capacity(60);
            let mut buf = rgba0;
            for i in 0..60u32 {
                let t0 = std::time::Instant::now();
                let recycled = pixels.replace(fw, fh, buf);
                rt.frame(0.24 + i as f64 * 0.04);
                renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target, &mut rt);
                times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                buf = if recycled.len() == (fw * fh * 4) as usize { recycled } else { vec![0u8; (fw * fh * 4) as usize] };
            }
            times_ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = times_ms[times_ms.len() / 2];
            let p95 = times_ms[(times_ms.len() * 95) / 100];
            let max = *times_ms.last().unwrap();
            eprintln!("RUNE_OFFSCREEN_BENCH: 60 frames ({fw}x{fh} avatar on {w}x{h}) p50={p50:.2}ms p95={p95:.2}ms max={max:.2}ms");
        }
    }

    #[test]
    fn ios_iphone15pm_and_duo_layout_snapshots() {
        use rune::render::{write_png, Gpu, Offscreen, Renderer, OFFSCREEN_FORMAT};
        use rune::{DisplayFeature, DisplayFeatureState};

        let ios_report = Report {
            checks: vec![
                Check { category: Category::Hardware, name: "Apple Metal GPU", status: Status::Ok, detail: "Metal GPU ready (Wav2Lip + Qwen3 + Qwen3-TTS + Whisper)".into(), hint: None },
                Check { category: Category::Hardware, name: "Device RAM", status: Status::Ok, detail: "8.0 GB unified memory".into(), hint: None },
                Check { category: Category::Hardware, name: "Audio output", status: Status::Ok, detail: "iPhone Speaker (48000 Hz, 2 ch)".into(), hint: None },
                Check { category: Category::Hardware, name: "Audio input", status: Status::Ok, detail: "iPhone Microphone (48000 Hz, 1 ch)".into(), hint: None },
                Check { category: Category::Hardware, name: "Model storage", status: Status::Ok, detail: "Documents/models (Files.app & Finder File Sharing enabled)".into(), hint: None },
                Check { category: Category::Models, name: "Wav2Lip model", status: Status::Ok, detail: "Metal FP16 safetensors (wav2lip_gan.safetensors)".into(), hint: None },
                Check { category: Category::Models, name: "LLM model", status: Status::Ok, detail: "Qwen3-1.7B Q4_K_M (on-device Metal)".into(), hint: None },
                Check { category: Category::Models, name: "ASR model", status: Status::Ok, detail: "Whisper-tiny multilingual (on-device Metal)".into(), hint: None },
                Check { category: Category::Models, name: "Voice / TTS", status: Status::Ok, detail: "Qwen3-TTS 0.6B voice clone (on-device Metal)".into(), hint: None },
                Check { category: Category::Models, name: "Avatar", status: Status::Ok, detail: "assets/fox9.json (126 frames)".into(), hint: None },
                Check { category: Category::Connections, name: "Offline mode", status: Status::Ok, detail: "100% standalone on-device (no internet or server required)".into(), hint: None },
            ],
            devices: Devices { available: vec!["Metal".into()], ov: "Metal".into(), llm: "Metal".into(), asr: "Metal".into(), sr: None, cache_dir: None },
        };

        let (fw, fh, rgba0) = if let Ok(av) = Avatar::load("assets/fox9.json") {
            let frames = Frames::new(&av, 520).unwrap();
            let mut raw = Vec::new();
            let (fw, fh) = frames.write_frame(0, None, &mut raw);
            (fw, fh, raw)
        } else {
            let (fw, fh) = (256u32, 384u32);
            let mut raw = vec![0u8; (fw * fh * 4) as usize];
            for px in raw.chunks_exact_mut(4) {
                px.copy_from_slice(&[90, 140, 220, 255]);
            }
            (fw, fh, raw)
        };

        // 1. iPhone 15 Pro Max (430x932 logical pt, Dynamic Island top=59, Home Indicator bottom=34)
        let (mut v_pm, _rt1, _) = make_test_view(Some(ios_report.clone()), Screen::Preflight, true);
        v_pm.avatar_pixels.set(fw, fh, rgba0.clone());
        v_pm.frame_size = Some((fw, fh));
        let mut rt_pm = build_app(v_pm, false).headless_runtime((430.0, 932.0), Env::new(true, 1.0));
        rt_pm.set_safe_area([59.0, 0.0, 34.0, 0.0]);
        rt_pm.frame(0.0);
        assert!(rt_pm.find("preflight-screen").is_some());
        let hdr = rt_pm.presented("preflight-header").expect("header presented").0;
        assert!(hdr[3] >= 59.0 + 40.0, "header respects Dynamic Island safe area: {hdr:?}");

        // Transition to Avatar screen with Chinese chat bubbles (reuse one Renderer per Runtime for glyph atlas)
        let snap_dir = std::env::var("RUNE_SNAP_DIR").ok().map(std::path::PathBuf::from);
        let gpu = snap_dir.as_ref().and_then(|_| Gpu::try_new(Gpu::instance(), None).ok());
        let mut pm_renderer = gpu.as_ref().map(|g| (Renderer::new(&g.device, OFFSCREEN_FORMAT), Offscreen::new(&g.device, 430, 932)));
        if let (Some(gpu), Some(dir), Some((renderer, target_pm))) = (&gpu, &snap_dir, pm_renderer.as_mut()) {
            std::fs::create_dir_all(dir).unwrap();
            renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, target_pm, &mut rt_pm);
            write_png(&dir.join("iphone15pm-preflight.png"), 430, 932, &target_pm.read(&gpu.device)).unwrap();
        }

        rt_pm.update(|s, tx| {
            s.enter_avatar(tx);
            s.status = "Speaking… (on-device Metal)".into();
            s.msgs.push((true, "你和韩立是什么关系？".into()));
            s.msgs.push((false, "我与韩立是好友，也是他的本命法宝青竹蜂云剑的器灵。".into()));
        });
        rt_pm.frame(0.10);
        assert!(rt_pm.find("duo-split").is_none(), "iPhone 15 Pro Max portrait uses single-pane layout");
        let av_rect = rt_pm.presented("avatar").expect("avatar presented on iPhone 15 PM").0;
        let st_rect = rt_pm.presented("stage").expect("stage presented on iPhone 15 PM").0;
        assert!(av_rect[1] >= 58.0, "avatar stays clear of Dynamic Island: {av_rect:?}");
        assert!(((av_rect[1] + av_rect[3]) - (st_rect[1] + st_rect[3])).abs() <= 2.0, "avatar stands on stage bottom");
        let mic_rect = rt_pm.presented("mic").expect("mic button presented").0;
        assert!(mic_rect[1] + mic_rect[3] <= 932.0 - 34.0, "mic clears Home Indicator: {mic_rect:?}");

        if let (Some(gpu), Some(dir), Some((renderer, target_pm))) = (&gpu, &snap_dir, pm_renderer.as_mut()) {
            renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, target_pm, &mut rt_pm);
            write_png(&dir.join("iphone15pm-avatar.png"), 430, 932, &target_pm.read(&gpu.device)).unwrap();
        }

        // 2. iPhone Duo unfolded (840x780 logical pt, vertical fold crease at x=414..426)
        let (mut v_duo, _rt2, _) = make_test_view(Some(ios_report), Screen::Avatar, true);
        v_duo.avatar_pixels.set(fw, fh, rgba0);
        v_duo.frame_size = Some((fw, fh));
        v_duo.status = "On-device Metal · Ready".into();
        v_duo.msgs.push((true, "请简单介绍一下你自己".into()));
        v_duo.msgs.push((false, "我本是灵界银月狼族的玲珑妖妃，如今化名银月陪伴在韩立身旁。".into()));
        v_duo.msgs.push((true, "青竹蜂云剑有什么厉害之处？".into()));
        v_duo.msgs.push((false, "此剑以万年雷击金雷竹炼制，能放出辟邪神雷，专克一切阴邪魔物。".into()));
        let mut rt_duo = build_app(v_duo, false).headless_runtime((840.0, 780.0), Env::new(true, 1.0));
        rt_duo.set_safe_area([28.0, 0.0, 24.0, 0.0]);
        rt_duo.set_display_features([DisplayFeature::fold(
            [414.0, 0.0, 12.0, 780.0],
            DisplayFeatureOrientation::Vertical,
            DisplayFeatureState::Flat,
        )]);
        rt_duo.frame(0.0);
        assert!(rt_duo.find("duo-split").is_some(), "iPhone Duo unfolded activates dual-pane layout");
        let duo_stage = rt_duo.presented("stage").expect("duo left stage").0;
        let duo_right = rt_duo.presented("duo-right").expect("duo right pane").0;
        assert!(duo_stage[0] + duo_stage[2] <= 414.5, "avatar pane stays strictly left of fold: {duo_stage:?}");
        assert!(duo_right[0] >= 425.5, "chat+controls pane stays strictly right of fold: {duo_right:?}");

        if let (Some(gpu), Some(dir)) = (&gpu, &snap_dir) {
            let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
            let target_duo = Offscreen::new(&gpu.device, 840, 780);
            renderer.render_runtime_to_offscreen(&gpu.device, &gpu.queue, &target_duo, &mut rt_duo);
            write_png(&dir.join("iphone-duo-unfolded.png"), 840, 780, &target_duo.read(&gpu.device)).unwrap();
        }
    }
}
