//! Native kiosk window (GPUI, Linux / Windows / macOS): opens immediately (<0.5 s) with a translucent Startup
//! Readiness Card and animated avatar while voice service and OpenVINO models load in parallel in the background.
//! No browser, H.264, Opus or WebRTC on the kiosk screen; the web page keeps serving phones (serve_app on PORT).
use crate::lipsync::Avatar;
use crate::prereq::{self, Report, Status};
use crate::stream::{self, Patch};
use crate::textinput::{self, Submit, TextInput};
use crate::App as Kiosk;
use anyhow::{Context as _, Result};
use axum::extract::ws::Message;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use futures_util::StreamExt;
use gpui::{
    div, img, linear_color_stop, linear_gradient, prelude::*, px, rgb, rgba, size, Application, Bounds, Context, Entity,
    Focusable, FontWeight, ImageSource, MouseButton, RenderImage, SharedString, Window, WindowBounds, WindowOptions,
};
use image::{GrayImage, RgbaImage};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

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
            Step::Voice => "Voice service",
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

/// Handle passed to the background startup loader to stream progress, deliver the ready App, and own the Voice guard.
#[derive(Clone)]
pub struct LoaderHandle {
    tx: EvTx,
    voice: Arc<Mutex<Option<crate::bundle::Voice>>>,
    stop: Arc<AtomicBool>,
}

impl LoaderHandle {
    pub fn report(&self, report: Report) {
        let _ = self.tx.unbounded_send(Ev::Report(report));
    }
    pub fn step(&self, step: Step, state: StepState) {
        let _ = self.tx.unbounded_send(Ev::Step(step, state));
    }
    pub fn avatar(&self, av: Arc<Avatar>) {
        let _ = self.tx.unbounded_send(Ev::Avatar(av));
    }
    pub fn set_voice(&self, v: crate::bundle::Voice) {
        let mut slot = self.voice.lock().unwrap();
        if self.stop.load(Ordering::SeqCst) {
            drop(v);
        } else {
            *slot = Some(v);
        }
    }
    pub fn clear_voice(&self) {
        drop(self.voice.lock().unwrap().take());
    }
    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
    pub fn ready(&self, app: Arc<Kiosk>) {
        let _ = self.tx.unbounded_send(Ev::Ready(app));
    }
    pub fn failed(&self, err: String) {
        let _ = self.tx.unbounded_send(Ev::Failed(err));
    }
}

/// Events into the UI thread.
enum Ev {
    Frame(Arc<RenderImage>),
    Speaking(bool),
    Server(serde_json::Value),
    Speech(Vec<f32>), // a hands-free utterance, 16 kHz
    Status(&'static str),
    Report(Report),
    Step(Step, StepState),
    Avatar(Arc<Avatar>),
    Ready(Arc<Kiosk>),
    Failed(String),
}
type EvTx = futures_channel::mpsc::UnboundedSender<Ev>;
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
    target_h: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    ev: EvTx,
    queue: Option<Arc<Mutex<Queue>>>,
) {
    std::thread::spawn(move || {
        if let Err(e) = media(&av, &player, &target_h, &stop, &ev, queue) {
            crate::log!("native media loop: {e:#}");
        }
    });
}

pub fn run(
    report: Report,
    avatar_path: String,
    initial_av: Option<Arc<Avatar>>,
    rt: tokio::runtime::Handle,
    start: impl Fn(Report, String, Option<Arc<Avatar>>, LoaderHandle, tokio::runtime::Handle) + Send + Sync + 'static,
) -> Result<()> {
    let (ev_tx, ev_rx) = futures_channel::mpsc::unbounded::<Ev>();
    let player = Arc::new(stream::Player::default());
    let speaker = Speaker::start().map_err(|e| crate::log!("native: no speaker ({e:#}), running silent")).ok();
    let mic = Arc::new(MicState::new(ev_tx.clone()));
    mic.paused.store(true, Ordering::Relaxed); // paused until models finish loading
    // Upgrade VAD to neural Silero VAD v5 on a background thread so window opening stays instant (<0.4 s).
    {
        let mic_vad = mic.clone();
        let cache_dir = report.devices.cache_dir.clone();
        std::thread::spawn(move || {
            let neural = Vad::auto(cache_dir.as_deref());
            if neural.is_neural() {
                *mic_vad.vad.lock().unwrap() = neural;
            }
        });
    }
    let mic_stream = start_mic(mic.clone()).map_err(|e| crate::log!("native: no microphone ({e:#})")).ok();
    let target_h = Arc::new(AtomicU32::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let voice: Arc<Mutex<Option<crate::bundle::Voice>>> = Arc::new(Mutex::new(None));
    let speaker_queue = speaker.as_ref().map(|s| s.queue.clone());

    // Ensure SIGTERM / SIGINT cleans up any live or starting GPT-SoVITS child process before exiting.
    {
        let (voice, stop) = (voice.clone(), stop.clone());
        rt.spawn(async move {
            crate::shutdown_signal().await;
            stop.store(true, Ordering::SeqCst);
            drop(voice.lock().unwrap().take());
            crate::bundle::shutdown_voice();
            std::process::exit(0);
        });
    }

    // Start rendering the idle avatar animation right away if the avatar loaded cleanly.
    let media_started = if let Some(av) = &initial_av {
        spawn_media(av.clone(), player.clone(), target_h.clone(), stop.clone(), ev_tx.clone(), speaker_queue.clone());
        true
    } else {
        false
    };

    let loader = LoaderHandle { tx: ev_tx.clone(), voice: voice.clone(), stop: stop.clone() };
    let start_fn: StartFn = Arc::new(start);
    let initial_loading = report.ok();
    if initial_loading {
        let (r, p, av, l, h, f) = (report.clone(), avatar_path.clone(), initial_av.clone(), loader.clone(), rt.clone(), start_fn.clone());
        std::thread::spawn(move || f(r, p, av, l, h));
    }

    let kiosk = std::env::var("KIOSK").is_ok_and(|v| v == "1");
    let has_mic = mic_stream.is_some();
    let stop_ui = stop.clone();
    Application::new().run(move |cx| {
        textinput::bind_keys(cx);
        let display = cx.primary_display().map(|d| d.bounds().size).unwrap_or(size(px(1080.), px(1920.)));
        let h = display.height * 0.9;
        let bounds = Bounds::centered(None, if kiosk { display } else { size(h * 0.62, h) }, cx);
        let opts = WindowOptions {
            window_bounds: Some(if kiosk { WindowBounds::Fullscreen(bounds) } else { WindowBounds::Windowed(bounds) }),
            titlebar: Some(gpui::TitlebarOptions { title: Some("銀月".into()), ..Default::default() }),
            app_id: Some("yinyue".into()),
            ..Default::default()
        };
        let mut ev_rx = Some(ev_rx);
        let (mic, target_h, stop, player, speaker_queue, ev_tx, loader, rt, start_fn, report, avatar_path, initial_av) = (
            mic.clone(),
            target_h.clone(),
            stop_ui.clone(),
            player.clone(),
            speaker_queue.clone(),
            ev_tx.clone(),
            loader.clone(),
            rt.clone(),
            start_fn.clone(),
            report.clone(),
            avatar_path.clone(),
            initial_av.clone(),
        );
        let window = cx.open_window(opts, |window, cx| {
            let input = cx.new(|cx| TextInput::new("…or type a message", cx));
            cx.new(|cx| {
                cx.subscribe_in(&input, window, |v: &mut View, _, e: &Submit, _, cx| v.send_text(e.0.clone(), cx)).detach();
                let mut rx = ev_rx.take().unwrap();
                cx.spawn_in(window, async move |this, cx| {
                    while let Some(e) = rx.next().await {
                        if this.update_in(cx, |v, window, cx| v.on_event(e, window, cx)).is_err() {
                            break;
                        }
                    }
                })
                .detach();
                let steps = default_steps(initial_av.as_deref());
                let mut v = View {
                    frame: None,
                    msgs: Vec::new(),
                    bot_open: false,
                    status: "".into(),
                    busy: false,
                    speaking: false,
                    turn: 0,
                    input,
                    send: None,
                    mic,
                    has_mic,
                    target_h,
                    stop,
                    player,
                    speaker_queue,
                    ev_tx,
                    loader,
                    rt,
                    start_fn,
                    report,
                    avatar_path,
                    avatar: initial_av,
                    media_started,
                    steps,
                    loading: initial_loading,
                    load_err: None,
                    show_card: true,
                    spinner: 0,
                };
                v.update_loading_status();
                if v.loading {
                    v.start_spinner(window, cx);
                }
                v
            })
        });
        match window {
            Ok(_) => cx.activate(true),
            Err(e) => {
                crate::log!("native: cannot open a window: {e:#}");
                cx.quit();
            }
        }
        cx.on_window_closed(|cx| cx.quit()).detach();
    });
    stop.store(true, Ordering::SeqCst);
    drop(voice.lock().unwrap().take()); // cleanly terminate bundled GPT-SoVITS child on window close
    crate::bundle::shutdown_voice(); // also kills any in-flight voice child still starting up
    drop((speaker, mic_stream)); // the audio streams live as long as the window
    Ok(())
}

/// Loop frames scaled to the window (BGRA, straight alpha: what gpui's RenderImage takes), plus how to paste a patch.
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
                            let mut bgra = vec![0u8; (cw * ph * 4) as usize];
                            if let Some(a) = alphas_ref.map(|v| &v[i]) {
                                let (aw, ah) = (a.width() as usize, a.height() as usize);
                                let a_raw = a.as_raw();
                                for y in 0..ph as usize {
                                    let ry = y.min(rh - 1) * rw;
                                    let ay = y.min(ah - 1) * aw;
                                    let drow = &mut bgra[y * cw as usize * 4..(y + 1) * cw as usize * 4];
                                    for x in 0..cw as usize {
                                        let sx = x + left as usize;
                                        let ro = (ry + sx.min(rw - 1)) * 3;
                                        let d = x * 4;
                                        drow[d] = rgb_raw[ro + 2];
                                        drow[d + 1] = rgb_raw[ro + 1];
                                        drow[d + 2] = rgb_raw[ro];
                                        drow[d + 3] = a_raw[ay + sx.min(aw - 1)];
                                    }
                                }
                            } else {
                                for y in 0..ph as usize {
                                    let ry = y.min(rh - 1) * rw;
                                    let drow = &mut bgra[y * cw as usize * 4..(y + 1) * cw as usize * 4];
                                    for x in 0..cw as usize {
                                        let sx = x + left as usize;
                                        let ro = (ry + sx.min(rw - 1)) * 3;
                                        let d = x * 4;
                                        drow[d] = rgb_raw[ro + 2];
                                        drow[d + 1] = rgb_raw[ro + 1];
                                        drow[d + 2] = rgb_raw[ro];
                                        drow[d + 3] = 255;
                                    }
                                }
                            }
                            let rgba = RgbaImage::from_raw(cw, ph, bgra).unwrap();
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

    fn frame(&self, t: u64, patch: Option<&Patch>) -> RgbaImage {
        let mut img = self.base[t as usize % self.base.len()].clone();
        if let Some(p) = patch {
            let px0 = p.x.saturating_sub(self.left);
            let (x0, y0) = ((px0 as f32 * self.k).round() as u32, (p.y as f32 * self.k).round() as u32);
            let x1 = (((px0 + p.img.width()) as f32 * self.k).round() as u32).min(img.width());
            let y1 = (((p.y + p.img.height()) as f32 * self.k).round() as u32).min(img.height());
            if x1 > x0 && y1 > y0 {
                let (sw, sh) = (x1 - x0, y1 - y0);
                let small = image::imageops::resize(&p.img, sw, sh, image::imageops::FilterType::Triangle);
                let iw = img.width() as usize;
                let src = small.as_raw();
                let dst: &mut [u8] = img.as_mut();
                let (x0, y0, sw, sh) = (x0 as usize, y0 as usize, sw as usize, sh as usize);
                for y in 0..sh {
                    let srow = &src[y * sw * 3..(y + 1) * sw * 3];
                    let drow = &mut dst[((y0 + y) * iw + x0) * 4..((y0 + y) * iw + x0 + sw) * 4];
                    for x in 0..sw {
                        let (s, d) = (x * 3, x * 4);
                        // RGB -> BGR; the mouth moves inside the cut-out so keep existing alpha in drow[d + 3]
                        drow[d] = srow[s + 2];
                        drow[d + 1] = srow[s + 1];
                        drow[d + 2] = srow[s];
                    }
                }
            }
        }
        img
    }
}

/// Media thread: frame clock -> scaled frame to the UI, audio to the speaker. Video is held back AV_DELAY frames
/// (default 2 = 80 ms) to match the audio's path through the speaker queue and device buffer.
fn media(av: &Avatar, player: &stream::Player, target_h: &AtomicU32, stop: &AtomicBool, ev: &EvTx, queue: Option<Arc<Mutex<Queue>>>) -> Result<()> {
    let h = loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        match target_h.load(Ordering::Relaxed) {
            0 => std::thread::sleep(std::time::Duration::from_millis(20)),
            h => break h,
        }
    };
    let t = std::time::Instant::now();
    let frames = Frames::new(av, h)?;
    crate::log!(
        "native: {} frames scaled to {}x{} in {:.1}s{}",
        frames.base.len(),
        frames.base[0].width(),
        frames.base[0].height(),
        t.elapsed().as_secs_f32(),
        if frames.has_alpha { " (cut-out)" } else { "" }
    );
    let delay: usize = crate::env("AV_DELAY", "2").parse().unwrap_or(2);
    let mut held: VecDeque<RgbaImage> = VecDeque::new();
    let ev1 = ev.clone();
    stream::clock_loop(player, stop, move |on| drop(ev1.unbounded_send(Ev::Speaking(on))), |t, patch, pcm| {
        held.push_back(frames.frame(t, patch));
        if held.len() > delay {
            let img = held.pop_front().unwrap();
            if ev.unbounded_send(Ev::Frame(Arc::new(RenderImage::new(vec![image::Frame::new(img)])))).is_err() {
                stop.store(true, Ordering::Relaxed); // window gone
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
    paused: AtomicBool, // she is thinking, talking, or still loading: hands-free must not fire
    held: Mutex<Vec<f32>>,
    vad: Mutex<Vad>,
    ev: EvTx,
}

impl MicState {
    fn new(ev: EvTx) -> Self {
        Self { rec: false.into(), hands_free: false.into(), paused: false.into(), held: Mutex::default(), vad: Mutex::new(Vad::default()), ev }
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
            Some(VadOut::Started) => drop(self.ev.unbounded_send(Ev::Status("Listening…"))),
            Some(VadOut::Speech(s)) => drop(self.ev.unbounded_send(Ev::Speech(s))),
            Some(VadOut::TooShort) => drop(self.ev.unbounded_send(Ev::Status("Hands-free: listening"))),
            None => {}
        }
    }
}

fn start_mic(st: Arc<MicState>) -> Result<cpal::Stream> {
    let dev = cpal::default_host().default_input_device().context("no input device")?;
    let cfg = dev.default_input_config()?.config();
    let (rate, ch) = (cfg.sample_rate, cfg.channels as usize);
    let (mut rs, mut pending, mut mono) = (Resampler::new(rate, 16_000), VecDeque::with_capacity(2048), Vec::with_capacity(4096));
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

use crate::vad::{self, Vad, VadOut};

struct View {
    frame: Option<Arc<RenderImage>>,
    msgs: Vec<(bool, String)>, // (from the visitor, text)
    bot_open: bool,            // the last bot bubble is still receiving text
    status: SharedString,
    busy: bool,
    speaking: bool,
    turn: u16,
    input: Entity<TextInput>,
    send: Option<tokio::sync::mpsc::Sender<Message>>,
    mic: Arc<MicState>,
    has_mic: bool,
    target_h: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    player: Arc<stream::Player>,
    speaker_queue: Option<Arc<Mutex<Queue>>>,
    ev_tx: EvTx,
    loader: LoaderHandle,
    rt: tokio::runtime::Handle,
    start_fn: StartFn,
    report: Report,
    avatar_path: String,
    avatar: Option<Arc<Avatar>>,
    media_started: bool,
    steps: [StepState; 5],
    loading: bool,
    load_err: Option<String>,
    show_card: bool,
    spinner: usize,
}

impl View {
    fn is_ready(&self) -> bool {
        self.send.is_some()
    }
    fn not_ready_msg(&self) -> &'static str {
        if self.loading { "Still loading…" } else { "Not ready — check prerequisites" }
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
        if !self.report.ok() {
            self.status = "Setup required — check prerequisites above".into();
            return;
        }
        if self.load_err.is_some() {
            self.status = "Startup failed — click Retry".into();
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
        self.status = if active.is_empty() { "Starting up…".into() } else { active.join(" · ").into() };
    }
    fn start_spinner(&self, window: &mut Window, cx: &mut Context<Self>) {
        cx.spawn_in(window, async move |this, cx| {
            loop {
                cx.background_executor().timer(std::time::Duration::from_millis(120)).await;
                let keep = this.update_in(cx, |v, _, cx| {
                    if !v.loading {
                        return false;
                    }
                    v.spinner = v.spinner.wrapping_add(1);
                    cx.notify();
                    true
                });
                if !matches!(keep, Ok(true)) {
                    break;
                }
            }
        })
        .detach();
    }
    fn sync_pause(&self) {
        self.mic.paused.store(!self.is_ready() || self.busy || self.speaking, Ordering::Relaxed);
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
    fn send_text(&mut self, text: String, cx: &mut Context<Self>) {
        let Some(send) = self.send.clone() else {
            self.status = self.not_ready_msg().into();
            return cx.notify();
        };
        self.start();
        self.add(true, text.clone());
        self.status = "Thinking…".into();
        let _ = send.try_send(Message::Text(serde_json::json!({"type": "chat", "text": text, "turn": self.turn}).to_string().into()));
        cx.notify();
    }
    fn send_speech(&mut self, pcm: Vec<f32>, cx: &mut Context<Self>) {
        let Some(send) = self.send.clone() else {
            self.status = self.not_ready_msg().into();
            return cx.notify();
        };
        self.start();
        let mut b = self.turn.to_le_bytes().to_vec();
        b.extend(pcm.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
        self.status = "Thinking…".into();
        let _ = send.try_send(Message::Binary(b.into()));
        cx.notify();
    }
    /// Interrupt her: the server drops the queued speech and the stream returns to the idle loop.
    fn barge_in(&mut self) {
        if let Some(send) = &self.send {
            if self.busy || self.speaking {
                self.turn = self.turn.wrapping_add(1);
                self.bot_open = false;
                self.busy = false;
                self.sync_pause();
                let _ = send.try_send(Message::Text(r#"{"type":"stop"}"#.into()));
            }
        }
    }
    fn mic_down(&mut self, cx: &mut Context<Self>) {
        if !self.is_ready() {
            self.status = self.not_ready_msg().into();
            return cx.notify();
        }
        if !self.has_mic {
            self.status = "Microphone unavailable".into();
            return cx.notify();
        }
        self.barge_in();
        self.mic.held.lock().unwrap().clear();
        self.mic.rec.store(true, Ordering::Relaxed);
        self.status = "Listening… release to send".into();
        cx.notify();
    }
    fn mic_up(&mut self, cx: &mut Context<Self>) {
        if !self.mic.rec.swap(false, Ordering::Relaxed) {
            return;
        }
        let pcm = std::mem::take(&mut *self.mic.held.lock().unwrap());
        if pcm.len() < 16_000 * 3 / 10 {
            self.status = "Too short – hold the button while you speak".into();
            return cx.notify();
        }
        self.send_speech(pcm, cx);
    }
    fn toggle_hands_free(&mut self, cx: &mut Context<Self>) {
        if !self.is_ready() {
            self.status = self.not_ready_msg().into();
            return cx.notify();
        }
        if !self.has_mic {
            self.status = "Microphone unavailable".into();
            return cx.notify();
        }
        let on = !self.mic.hands_free.fetch_xor(true, Ordering::Relaxed);
        self.mic.vad.lock().unwrap().reset();
        self.status = if on { "Hands-free: listening" } else { "" }.into();
        cx.notify();
    }
    fn retry(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.loading || self.is_ready() {
            return;
        }
        self.loader.clear_voice();
        self.loading = true;
        self.load_err = None;
        self.show_card = true;
        self.steps = default_steps(self.avatar.as_deref());
        self.status = "Checking prerequisites…".into();
        self.start_spinner(window, cx);
        let (avatar_path, existing_av, loader, rt, start_fn) =
            (self.avatar_path.clone(), self.avatar.clone(), self.loader.clone(), self.rt.clone(), self.start_fn.clone());
        std::thread::spawn(move || {
            let report = prereq::run(&avatar_path);
            report.print();
            loader.report(report.clone());
            if !report.ok() {
                return;
            }
            start_fn(report, avatar_path, existing_av, loader, rt);
        });
        cx.notify();
    }

    fn on_event(&mut self, e: Ev, window: &mut Window, cx: &mut Context<Self>) {
        match e {
            Ev::Frame(f) => {
                if let Some(old) = self.frame.replace(f) {
                    let _ = window.drop_image(old); // free its texture: a new frame every 40 ms
                }
            }
            Ev::Speaking(on) => {
                self.speaking = on;
                self.sync_pause();
                if self.is_ready() {
                    if on { self.status = "Speaking…".into() } else { self.idle_status() }
                }
            }
            Ev::Speech(pcm) => {
                if self.is_ready() && !self.busy && !self.speaking {
                    self.send_speech(pcm, cx)
                }
            }
            Ev::Status(s) => {
                if self.is_ready() {
                    self.status = s.into();
                }
            }
            Ev::Report(report) => {
                let ok = report.ok();
                self.report = report;
                if !ok {
                    self.loading = false;
                    self.show_card = true;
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
                    spawn_media(av.clone(), self.player.clone(), self.target_h.clone(), self.stop.clone(), self.ev_tx.clone(), self.speaker_queue.clone());
                }
                self.avatar = Some(av);
            }
            Ev::Ready(app) => {
                let (in_tx, in_rx) = tokio::sync::mpsc::channel::<Message>(64);
                let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<Message>(256);
                let incoming = futures_util::stream::unfold(in_rx, |mut r| async move { r.recv().await.map(|m| (m, r)) });
                self.rt.spawn(crate::conversation(incoming, out_tx, app, self.player.clone()));
                let ev = self.ev_tx.clone();
                self.rt.spawn(async move {
                    while let Some(m) = out_rx.recv().await {
                        if let Message::Text(t) = m {
                            let _ = ev.unbounded_send(Ev::Server(serde_json::from_str(&t).unwrap_or_default()));
                        }
                    }
                });
                self.send = Some(in_tx);
                self.loading = false;
                self.load_err = None;
                self.show_card = false;
                self.sync_pause();
                self.idle_status();
                window.focus(&self.input.read(cx).focus_handle(cx));
            }
            Ev::Failed(err) => {
                self.loading = false;
                self.load_err = Some(err);
                self.show_card = true;
                self.update_loading_status();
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
                            self.status = format!("Error: {text}").into()
                        } else if !self.speaking {
                            self.idle_status()
                        }
                    }
                }
            }
        }
        cx.notify();
    }

    fn readiness_card(&self, u: f32, cx: &mut Context<Self>) -> impl IntoElement {
        const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let ready = self.is_ready();
        let failed = !self.report.ok() || self.load_err.is_some();
        let title = if !self.report.ok() {
            "銀月 · Setup Required"
        } else if self.load_err.is_some() {
            "銀月 · Startup Failed"
        } else if ready {
            "銀月 · System Readiness"
        } else {
            "銀月 · Starting Up…"
        };
        let spin = SPIN[self.spinner % SPIN.len()];

        let show_steps = self.report.ok() && (!ready || self.load_err.is_some());
        let steps_section = show_steps.then(|| {
            div()
                .flex()
                .flex_col()
                .gap(px(4. * u))
                .child(div().text_size(px(11. * u)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(MUTED)).child("LOADING"))
                .children(Step::ALL.into_iter().map(|step| {
                    let (icon, color, detail): (&str, u32, String) = match &self.steps[step as usize] {
                        StepState::Pending => ("○", MUTED, "Waiting…".into()),
                        StepState::Running(msg) => (spin, ACCENT, msg.clone()),
                        StepState::Done(msg) => ("✓", OK, msg.clone()),
                        StepState::Failed(msg) => ("✗", FAIL, msg.clone()),
                    };
                    div()
                        .flex()
                        .items_start()
                        .gap(px(8. * u))
                        .text_size(px(13. * u))
                        .child(div().w(px(16. * u)).flex_none().text_color(rgb(color)).child(icon))
                        .child(div().font_weight(FontWeight::SEMIBOLD).flex_none().child(step.label()))
                        .child(div().flex_1().text_color(rgb(0xb4b8c4)).child(detail))
                }))
        });

        let checks_section = div()
            .flex()
            .flex_col()
            .gap(px(4. * u))
            .child(div().text_size(px(11. * u)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(MUTED)).child("PREREQUISITES"))
            .children(self.report.checks.iter().map(|c| {
                let (icon, color) = match c.status {
                    Status::Ok => ("✓", OK),
                    Status::Warn => ("⚠", WARN),
                    Status::Fail => ("✗", FAIL),
                };
                let hint_color = if c.status == Status::Fail { 0xff9494 } else { WARN };
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2. * u))
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(8. * u))
                            .text_size(px(13. * u))
                            .child(div().w(px(16. * u)).flex_none().text_color(rgb(color)).child(icon))
                            .child(div().font_weight(FontWeight::SEMIBOLD).flex_none().child(c.name))
                            .child(div().flex_1().text_color(rgb(0xb4b8c4)).child(c.detail.clone())),
                    )
                    .children(c.hint.as_ref().filter(|_| c.status != Status::Ok).map(|h| {
                        div().pl(px(24. * u)).text_size(px(12. * u)).text_color(rgb(hint_color)).child(h.clone())
                    }))
            }));

        let err_banner = self.load_err.as_ref().map(|e| {
            div()
                .p(px(10. * u))
                .rounded(px(8. * u))
                .bg(rgba(0xe5484d26))
                .border_1()
                .border_color(rgb(FAIL))
                .text_size(px(13. * u))
                .text_color(rgb(0xffb4b4))
                .child(e.clone())
        });

        let footer = ((failed && !self.loading) || ready).then(|| {
            div()
                .flex()
                .justify_end()
                .gap(px(8. * u))
                .pt(px(4. * u))
                .children((failed && !self.loading).then(|| {
                    div()
                        .id("retry")
                        .flex()
                        .items_center()
                        .justify_center()
                        .h(px(38. * u))
                        .px(px(18. * u))
                        .rounded(px(8. * u))
                        .bg(rgb(ACCENT))
                        .text_size(px(14. * u))
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_color(rgb(0xffffff))
                        .cursor_pointer()
                        .on_click(cx.listener(|v, _, window, cx| v.retry(window, cx)))
                        .child("Retry")
                }))
                .children(ready.then(|| {
                    div()
                        .id("dismiss-card")
                        .flex()
                        .items_center()
                        .justify_center()
                        .h(px(38. * u))
                        .px(px(16. * u))
                        .rounded(px(8. * u))
                        .bg(rgb(PANEL))
                        .border_1()
                        .border_color(rgb(0x3a3f4d))
                        .text_size(px(14. * u))
                        .text_color(rgb(0xe8e8ea))
                        .cursor_pointer()
                        .on_click(cx.listener(|v, _, _, cx| {
                            v.show_card = false;
                            cx.notify();
                        }))
                        .child("Dismiss")
                }))
        });

        div()
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .p(px(16. * u))
            .bg(rgba(0x0e0f1299))
            .child(
                div()
                    .w(relative_w(0.92))
                    .max_w(px(520. * u))
                    .max_h(relative_w(0.92))
                    .flex()
                    .flex_col()
                    .gap(px(10. * u))
                    .p(px(16. * u))
                    .rounded(px(14. * u))
                    .bg(rgba(0x181a20eb))
                    .border_1()
                    .border_color(rgb(0x2e3340))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(div().text_size(px(16. * u)).font_weight(FontWeight::SEMIBOLD).child(title))
                            .children(ready.then(|| {
                                div()
                                    .id("close-card")
                                    .px(px(6. * u))
                                    .text_size(px(15. * u))
                                    .text_color(rgb(MUTED))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|v, _, _, cx| {
                                        v.show_card = false;
                                        cx.notify();
                                    }))
                                    .child("✕")
                            })),
                    )
                    .child(
                        div()
                            .id("readiness-body")
                            .flex_1()
                            .min_h(px(0.))
                            .overflow_y_scroll()
                            .flex()
                            .flex_col()
                            .gap(px(10. * u))
                            .children(steps_section)
                            .child(checks_section)
                            .children(err_banner),
                    )
                    .children(footer),
            )
    }
}

const BG: u32 = 0x0e0f12;
const PANEL: u32 = 0x181a20;
const ACCENT: u32 = 0x4f8cff;
const REC: u32 = 0xe5484d;
const OK: u32 = 0x3dd68c;
const WARN: u32 = 0xf5a623;
const FAIL: u32 = 0xe5484d;
const MUTED: u32 = 0x8a8d96;
const DISABLED: u32 = 0x2c303a;

impl Render for View {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.target_h.load(Ordering::Relaxed) == 0 {
            // the avatar fills most of the window height: scale the loop frames to that, in device pixels
            let h = (window.viewport_size().height * window.scale_factor()).to_f64() as u32; // at most this tall: GPU downscaling a little is fine
            self.target_h.store(h.max(256), Ordering::Relaxed);
        }
        // sizes are for a ~600 px wide window; a portrait kiosk screen (1080 px) scales everything up to match
        let u = (window.viewport_size().width.to_f64() as f32 / 600.).clamp(1.0, 2.0);
        let font = if cfg!(windows) {
            "Microsoft YaHei UI"
        } else if cfg!(target_os = "macos") {
            "PingFang SC"
        } else {
            "Noto Sans CJK SC"
        };
        let ready = self.is_ready();
        let rec = self.mic.rec.load(Ordering::Relaxed);
        let hf = self.mic.hands_free.load(Ordering::Relaxed);
        let card_visible = self.show_card || !self.report.ok() || self.load_err.is_some();
        let warns = self.report.warnings();
        let button = |id: &'static str, label: &'static str, bg: u32| {
            div()
                .id(id)
                .flex()
                .items_center()
                .justify_center()
                .h(px(56. * u))
                .px(px(18. * u))
                .rounded(px(10. * u))
                .bg(rgb(bg))
                .text_color(rgb(if ready { 0xffffff } else { MUTED }))
                .cursor_pointer()
                .child(label)
        };
        let stage = div()
            .flex_1()
            .min_h(px(0.))
            .relative()
            .overflow_hidden()
            .flex()
            .justify_center()
            .items_end()
            .bg(linear_gradient(180., linear_color_stop(rgb(0x2b3550), 0.), linear_color_stop(rgb(0x12151d), 1.)))
            .child(match &self.frame {
                Some(f) => {
                    // contain, standing on the panel: fill the height unless that would be wider than the window
                    let sz = f.size(0);
                    let (vw, vh) = (window.viewport_size().width.to_f64() as f32, window.viewport_size().height.to_f64() as f32 - 190. * u);
                    let i = img(ImageSource::Render(f.clone()));
                    let ar = u32::from(sz.width) as f32 / u32::from(sz.height) as f32;
                    let (w, h) = if vw / vh.max(1.) > ar { (vh * ar, vh) } else { (vw, vw / ar) };
                    i.w(px(w)).h(px(h)).flex_none().into_any_element()
                }
                None => div().size_full().into_any_element(),
            })
            .child(
                div()
                    .absolute()
                    .bottom_0()
                    .left_0()
                    .right_0()
                    .flex()
                    .flex_col()
                    .gap(px(6. * u))
                    .p(px(12. * u))
                    .children(self.msgs.iter().rev().take(4).rev().map(|(user, t)| {
                        let b = div().max_w(relative_w(0.85)).px(px(12. * u)).py(px(8. * u)).rounded(px(12. * u)).child(t.clone());
                        let row = div().flex().w_full();
                        if *user {
                            row.justify_end().child(b.bg(rgba(0x4f8cffe6)).text_color(rgb(0xffffff)))
                        } else {
                            row.justify_start().child(b.bg(rgba(0x181a20d9)))
                        }
                    })),
            )
            .children(card_visible.then(|| self.readiness_card(u, cx)));

        let status_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8. * u))
            .px(px(16. * u))
            .pt(px(6. * u))
            .min_h(px(22. * u))
            .text_size(px(14. * u))
            .child(div().flex_1().truncate().text_color(rgb(MUTED)).child(self.status.clone()))
            .children((ready && warns > 0).then(|| {
                let label = if warns == 1 { "⚠ 1 warning".to_string() } else { format!("⚠ {warns} warnings") };
                div()
                    .id("warn-pill")
                    .px(px(8. * u))
                    .py(px(2. * u))
                    .rounded(px(999. * u))
                    .bg(rgba(0xf5a62326))
                    .border_1()
                    .border_color(rgb(WARN))
                    .text_size(px(12. * u))
                    .text_color(rgb(WARN))
                    .cursor_pointer()
                    .on_click(cx.listener(|v, _, _, cx| {
                        v.show_card = !v.show_card;
                        cx.notify();
                    }))
                    .child(label)
            }));

        let send_bg = if ready { ACCENT } else { DISABLED };
        let mic_bg = if !ready { DISABLED } else if rec { REC } else { ACCENT };
        let hf_bg = if !ready { DISABLED } else if hf { REC } else { PANEL };

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG))
            .text_color(rgb(0xe8e8ea))
            .font_family(font)
            .text_size(px(18. * u))
            .child(stage)
            .child(status_bar)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(8. * u))
                    .p(px(12. * u))
                    .child(
                        div()
                            .flex()
                            .gap(px(8. * u))
                            .child(div().flex_1().h(px(52. * u)).px(px(14. * u)).rounded(px(10. * u)).border_1().border_color(rgb(0x333333)).bg(rgb(PANEL)).child(self.input.clone()))
                            .child(button("send", "Send", send_bg).on_click(cx.listener(|v, _, window, cx| {
                                if !v.is_ready() {
                                    v.status = v.not_ready_msg().into();
                                    return cx.notify();
                                }
                                v.input.update(cx, |i, cx| i.submit(window, cx));
                            }))),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8. * u))
                            .child(
                                button("mic", "Hold to talk", mic_bg)
                                    .flex_1()
                                    .on_mouse_down(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_down(cx)))
                                    .on_mouse_up(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_up(cx)))
                                    .on_mouse_up_out(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_up(cx))),
                            )
                            .child(
                                button("hf", "Hands-free", hf_bg)
                                    .border_1()
                                    .border_color(rgb(if ready && hf { REC } else { 0x333333 }))
                                    .on_click(cx.listener(|v, _, _, cx| v.toggle_hands_free(cx))),
                            ),
                    ),
            )
    }
}

fn relative_w(f: f32) -> gpui::DefiniteLength {
    gpui::relative(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_paste_swizzles_rgb_to_bgr_and_preserves_alpha() {
        let mut base = RgbaImage::new(10, 10);
        for p in base.pixels_mut() {
            *p = image::Rgba([10, 20, 30, 177]); // BGRA with alpha=177
        }
        let frames = Frames { base: vec![base], k: 1.0, left: 2, has_alpha: true };
        let patch = Patch { x: 4, y: 3, img: image::RgbImage::from_pixel(4, 3, image::Rgb([200, 100, 50])) };
        let out = frames.frame(0, Some(&patch));
        // Inside patch: x = (4 - 2)..(4 - 2 + 4) = 2..6, y = 3..6 -> BGR=(50, 100, 200), alpha preserved (177)
        assert_eq!(out.get_pixel(2, 3).0, [50, 100, 200, 177]);
        assert_eq!(out.get_pixel(5, 5).0, [50, 100, 200, 177]);
        // Outside patch: unchanged
        assert_eq!(out.get_pixel(1, 3).0, [10, 20, 30, 177]);
        assert_eq!(out.get_pixel(6, 5).0, [10, 20, 30, 177]);
    }
}
