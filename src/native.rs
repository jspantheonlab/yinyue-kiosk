//! Native kiosk window (GPUI, Linux / Windows / macOS): the avatar, chat, text box, hold-to-talk and hands-free mic,
//! drawn straight from the frame clock in this process. No browser, H.264, Opus or WebRTC on the kiosk screen; the
//! web page keeps serving phones (serve_app runs alongside on PORT).
//!
//! Threads: the media thread runs `stream::clock_loop`, builds each frame (loop frame + lip-sync patch, scaled to the
//! window) and queues its audio for the speaker; the conversation runs on tokio exactly as for a web visitor (same
//! JSON messages); the UI thread renders and owns the audio devices.
use crate::lipsync::Avatar;
use crate::stream::{self, Patch};
use crate::textinput::{self, Submit, TextInput};
use crate::App as Kiosk;
use anyhow::{Context as _, Result};
use axum::extract::ws::Message;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use futures_util::StreamExt;
use gpui::{
    div, img, linear_color_stop, linear_gradient, prelude::*, px, rgb, rgba, size, Application, Bounds, Context, Entity,
    Focusable, ImageSource, MouseButton, RenderImage, SharedString, Window, WindowBounds, WindowOptions,
};
use image::RgbaImage;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

/// Events into the UI thread.
enum Ev {
    Frame(Arc<RenderImage>),
    Speaking(bool),
    Server(serde_json::Value),
    Speech(Vec<f32>), // a hands-free utterance, 16 kHz
    Status(&'static str),
}
type EvTx = futures_channel::mpsc::UnboundedSender<Ev>;

pub fn run(app: Arc<Kiosk>, rt: tokio::runtime::Handle) -> Result<()> {
    let (ev_tx, ev_rx) = futures_channel::mpsc::unbounded::<Ev>();
    // the conversation: same protocol as a web visitor, over in-process channels
    let player = Arc::new(stream::Player::default());
    let (in_tx, in_rx) = tokio::sync::mpsc::channel::<Message>(64);
    let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<Message>(256);
    let incoming = futures_util::stream::unfold(in_rx, |mut r| async move { r.recv().await.map(|m| (m, r)) });
    rt.spawn(crate::conversation(incoming, out_tx, app.clone(), player.clone()));
    let ev = ev_tx.clone();
    rt.spawn(async move {
        while let Some(m) = out_rx.recv().await {
            if let Message::Text(t) = m {
                let _ = ev.unbounded_send(Ev::Server(serde_json::from_str(&t).unwrap_or_default()));
            }
        }
    });
    let speaker = Speaker::start().map_err(|e| crate::log!("native: no speaker ({e:#}), running silent")).ok();
    let mic = Arc::new(MicState::new(ev_tx.clone()));
    let mic_stream = start_mic(mic.clone()).map_err(|e| crate::log!("native: no microphone ({e:#})")).ok();
    // the media thread starts once the window knows how big the avatar is drawn
    let target_h = Arc::new(AtomicU32::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    {
        let (av, target_h, stop, ev, queue) = (app.av.clone(), target_h.clone(), stop.clone(), ev_tx.clone(), speaker.as_ref().map(|s| s.queue.clone()));
        std::thread::spawn(move || {
            if let Err(e) = media(&av, &player, &target_h, &stop, &ev, queue) {
                crate::log!("native media loop: {e:#}");
            }
        });
    }
    let kiosk = std::env::var("KIOSK").is_ok_and(|v| v == "1");
    let has_mic = mic_stream.is_some();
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
        let (mic, target_h) = (mic.clone(), target_h.clone());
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
                View { frame: None, msgs: Vec::new(), bot_open: false, status: "Loading…".into(), busy: false, speaking: false, turn: 0, input, send: in_tx, mic, has_mic, target_h }
            })
        });
        match window {
            Ok(w) => {
                let _ = w.update(cx, |v, window, cx| window.focus(&v.input.read(cx).focus_handle(cx)));
                cx.activate(true);
            }
            Err(e) => {
                crate::log!("native: cannot open a window: {e:#}");
                cx.quit();
            }
        }
        cx.on_window_closed(|cx| cx.quit()).detach();
    });
    stop.store(true, Ordering::Relaxed);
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
        // trim the columns that are transparent in every frame, so she is centred in the window whatever the crop
        let (left, right) = match av.alpha(0) {
            None => (0, pw),
            Some(_) => {
                let mut cols = vec![false; pw as usize];
                for i in 0..n {
                    let a = image::load_from_memory(av.alpha(i).unwrap())?.to_luma8();
                    for (x, _, p) in a.enumerate_pixels() {
                        if p.0[0] > 24 && (x as usize) < cols.len() {
                            cols[x as usize] = true;
                        }
                    }
                }
                let l = cols.iter().position(|&c| c).unwrap_or(0) as u32;
                let r = cols.iter().rposition(|&c| c).map_or(pw, |r| r as u32 + 1);
                let m = (r - l) / 50; // small margin
                (l.saturating_sub(m), (r + m).min(pw))
            }
        };
        let cw = right - left;
        let w = ((cw as f32 * k).round() as u32).max(1);
        let per = n.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let mut base = vec![RgbaImage::new(1, 1); n];
        std::thread::scope(|s| {
            let jobs: Vec<_> = base
                .chunks_mut(per)
                .enumerate()
                .map(|(c, chunk)| {
                    s.spawn(move || -> Result<()> {
                        for (j, dst) in chunk.iter_mut().enumerate() {
                            let i = c * per + j;
                            let rgb = image::load_from_memory(av.jpeg(i))?.to_rgb8();
                            let a = av.alpha(i).map(image::load_from_memory).transpose()?.map(|a| a.to_luma8());
                            let mut rgba = RgbaImage::new(cw, ph);
                            for (x, y, p) in rgba.enumerate_pixels_mut() {
                                let sx = x + left;
                                let c = rgb.get_pixel(sx, y).0;
                                *p = image::Rgba([c[2], c[1], c[0], a.as_ref().map_or(255, |a| a.get_pixel(sx.min(a.width() - 1), y.min(a.height() - 1)).0[0])]);
                            }
                            *dst = image::imageops::resize(&rgba, w, h, image::imageops::FilterType::Triangle);
                        }
                        Ok(())
                    })
                })
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap())
        })?;
        Ok(Self { base, k, left, has_alpha: av.alpha(0).is_some() })
    }

    fn frame(&self, t: u64, patch: Option<&Patch>) -> RgbaImage {
        let mut img = self.base[t as usize % self.base.len()].clone();
        if let Some(p) = patch {
            let px0 = p.x.saturating_sub(self.left);
            let (x0, y0) = ((px0 as f32 * self.k).round() as u32, (p.y as f32 * self.k).round() as u32);
            let x1 = (((px0 + p.img.width()) as f32 * self.k).round() as u32).min(img.width());
            let y1 = (((p.y + p.img.height()) as f32 * self.k).round() as u32).min(img.height());
            if x1 > x0 && y1 > y0 {
                let small = image::imageops::resize(&p.img, x1 - x0, y1 - y0, image::imageops::FilterType::Triangle);
                for (x, y, c) in small.enumerate_pixels() {
                    let d = img.get_pixel_mut(x0 + x, y0 + y);
                    d.0 = [c[2], c[1], c[0], d.0[3]]; // the mouth moves inside the cut-out: keep the mask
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
    crate::log!("native: {} frames scaled to {}x{} in {:.1}s{}", frames.base.len(), frames.base[0].width(), frames.base[0].height(), t.elapsed().as_secs_f32(), if frames.has_alpha { " (cut-out)" } else { "" });
    let _ = ev.unbounded_send(Ev::Status(""));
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
    paused: AtomicBool, // she is thinking or talking: hands-free must not hear her own voice
    held: Mutex<Vec<f32>>,
    vad: Mutex<Vad>,
    ev: EvTx,
}

impl MicState {
    fn new(ev: EvTx) -> Self {
        Self { rec: false.into(), hands_free: false.into(), paused: false.into(), held: Mutex::default(), vad: Mutex::new(Vad::default()), ev }
    }

    fn block(&self, b: &[f32]) {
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
    let (mut rs, mut pending, mut mono) = (Resampler::new(rate, 16_000), VecDeque::new(), Vec::new());
    let s = dev.build_input_stream::<f32, _, _>(
        cfg,
        move |data, _| {
            mono.clear();
            mono.extend(data.chunks(ch).map(|f| f.iter().sum::<f32>() / ch as f32));
            rs.push(&mono, &mut pending);
            while pending.len() >= vad::BLOCK {
                let b: Vec<f32> = pending.drain(..vad::BLOCK).collect();
                st.block(&b);
            }
        },
        |e| crate::log!("microphone: {e}"),
        None,
    )?;
    s.play()?;
    crate::log!("native: microphone {rate} Hz, {ch} ch");
    Ok(s)
}

use vad::{Vad, VadOut};
mod vad {
    //! Energy voice detector with an adaptive noise floor: a port of the web page's hands-free mode.
    pub const BLOCK: usize = 128; // 8 ms at 16 kHz
    const START: usize = 19; // 150 ms of voice starts an utterance
    const END: usize = 88; // 700 ms of silence ends it
    const PRE: usize = 38; // keep 300 ms before the start
    const MIN: usize = 50; // shorter than 400 ms: ignored
    const MAX: usize = 16_000 * 15 / BLOCK; // 15 s at most

    pub enum VadOut {
        Started,
        Speech(Vec<f32>),
        TooShort,
    }

    pub struct Vad {
        floor: f32,
        on: bool,
        voiced: usize,
        silent: usize,
        pre: std::collections::VecDeque<Vec<f32>>,
        buf: Vec<Vec<f32>>,
    }

    impl Default for Vad {
        fn default() -> Self {
            Self { floor: 0.003, on: false, voiced: 0, silent: 0, pre: Default::default(), buf: Vec::new() }
        }
    }

    impl Vad {
        pub fn reset(&mut self) {
            *self = Self { floor: self.floor, ..Default::default() };
        }

        pub fn push(&mut self, b: &[f32]) -> Option<VadOut> {
            let rms = (b.iter().map(|s| s * s).sum::<f32>() / b.len() as f32).sqrt();
            let loud = rms > (self.floor * 3.0).max(0.01);
            if !self.on {
                self.pre.push_back(b.to_vec());
                if self.pre.len() > PRE {
                    self.pre.pop_front();
                }
                if !loud {
                    self.floor = 0.95 * self.floor + 0.05 * rms;
                }
                self.voiced = if loud { self.voiced + 1 } else { 0 };
                if self.voiced >= START {
                    self.on = true;
                    self.buf = self.pre.drain(..).collect();
                    self.silent = 0;
                    return Some(VadOut::Started);
                }
                return None;
            }
            self.buf.push(b.to_vec());
            self.silent = if loud { 0 } else { self.silent + 1 };
            if self.silent >= END || self.buf.len() >= MAX {
                let keep = (self.buf.len() + 12).saturating_sub(self.silent).min(self.buf.len()); // trim trailing silence, keep ~100 ms
                let speech: Vec<f32> = self.buf[..keep].concat();
                let n = keep;
                self.reset();
                return Some(if n >= MIN { VadOut::Speech(speech) } else { VadOut::TooShort });
            }
            None
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        #[test]
        fn detects_one_utterance() {
            let mut v = Vad::default();
            let quiet = vec![0.001f32; BLOCK];
            let loud: Vec<f32> = (0..BLOCK).map(|i| if i % 2 == 0 { 0.2 } else { -0.2 }).collect();
            let mut out = Vec::new();
            for _ in 0..50 { out.extend(v.push(&quiet)); }
            for _ in 0..100 { out.extend(v.push(&loud)); } // 0.8 s of voice
            for _ in 0..100 { out.extend(v.push(&quiet)); }
            assert!(matches!(out[0], VadOut::Started));
            match &out[1] {
                VadOut::Speech(s) => assert!(s.len() >= 100 * BLOCK && s.len() < 160 * BLOCK, "{}", s.len()),
                _ => panic!("no speech"),
            }
            assert_eq!(out.len(), 2);
        }
    }
}

struct View {
    frame: Option<Arc<RenderImage>>,
    msgs: Vec<(bool, String)>, // (from the visitor, text)
    bot_open: bool,            // the last bot bubble is still receiving text
    status: SharedString,
    busy: bool,
    speaking: bool,
    turn: u16,
    input: Entity<TextInput>,
    send: tokio::sync::mpsc::Sender<Message>,
    mic: Arc<MicState>,
    has_mic: bool,
    target_h: Arc<AtomicU32>,
}

impl View {
    fn idle_status(&mut self) {
        self.status = if self.busy { "Thinking…" } else if self.mic.hands_free.load(Ordering::Relaxed) { "Hands-free: listening" } else { "" }.into();
    }
    fn sync_pause(&self) {
        self.mic.paused.store(self.busy || self.speaking, Ordering::Relaxed);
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
        self.start();
        self.add(true, text.clone());
        self.status = "Thinking…".into();
        let _ = self.send.try_send(Message::Text(serde_json::json!({"type": "chat", "text": text, "turn": self.turn}).to_string().into()));
        cx.notify();
    }
    fn send_speech(&mut self, pcm: Vec<f32>, cx: &mut Context<Self>) {
        self.start();
        let mut b = self.turn.to_le_bytes().to_vec();
        b.extend(pcm.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
        self.status = "Thinking…".into();
        let _ = self.send.try_send(Message::Binary(b.into()));
        cx.notify();
    }
    /// Interrupt her: the server drops the queued speech and the stream returns to the idle loop.
    fn barge_in(&mut self) {
        if self.busy || self.speaking {
            self.turn = self.turn.wrapping_add(1);
            self.bot_open = false;
            self.busy = false;
            self.sync_pause();
            let _ = self.send.try_send(Message::Text(r#"{"type":"stop"}"#.into()));
        }
    }
    fn mic_down(&mut self, cx: &mut Context<Self>) {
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
        if !self.has_mic {
            self.status = "Microphone unavailable".into();
            return cx.notify();
        }
        let on = !self.mic.hands_free.fetch_xor(true, Ordering::Relaxed);
        self.mic.vad.lock().unwrap().reset();
        self.status = if on { "Hands-free: listening" } else { "" }.into();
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
                if on { self.status = "Speaking…".into() } else { self.idle_status() }
            }
            Ev::Speech(pcm) => {
                if !self.busy && !self.speaking {
                    self.send_speech(pcm, cx)
                }
            }
            Ev::Status(s) => self.status = s.into(),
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
}

const BG: u32 = 0x0e0f12;
const PANEL: u32 = 0x181a20;
const ACCENT: u32 = 0x4f8cff;
const REC: u32 = 0xe5484d;

impl Render for View {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if self.target_h.load(Ordering::Relaxed) == 0 {
            // the avatar fills most of the window height: scale the loop frames to that, in device pixels
            let h = (window.viewport_size().height * window.scale_factor()).to_f64() as u32; // at most this tall: GPU downscaling a little is fine
            self.target_h.store(h.max(256), Ordering::Relaxed);
        }
        // sizes are for a ~600 px wide window; a portrait kiosk screen (1080 px) scales everything up to match
        let u = (window.viewport_size().width.to_f64() as f32 / 600.).clamp(1.0, 2.0);
        let font = if cfg!(windows) { "Microsoft YaHei UI" } else if cfg!(target_os = "macos") { "PingFang SC" } else { "Noto Sans CJK SC" };
        let rec = self.mic.rec.load(Ordering::Relaxed);
        let hf = self.mic.hands_free.load(Ordering::Relaxed);
        let button = |id: &'static str, label: &'static str, bg: u32| {
            div().id(id).flex().items_center().justify_center().h(px(56. * u)).px(px(18. * u)).rounded(px(10. * u)).bg(rgb(bg)).text_color(rgb(0xffffff)).cursor_pointer().child(label)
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
                None => div().size_full().flex().items_center().justify_center().text_color(rgb(0x8a8d96)).child("Loading…").into_any_element(),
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
                        if *user { row.justify_end().child(b.bg(rgba(0x4f8cffe6)).text_color(rgb(0xffffff))) } else { row.justify_start().child(b.bg(rgba(0x181a20d9))) }
                    })),
            );
        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(BG))
            .text_color(rgb(0xe8e8ea))
            .font_family(font)
            .text_size(px(18. * u))
            .child(stage)
            .child(div().px(px(16. * u)).pt(px(6. * u)).min_h(px(20. * u)).text_size(px(14. * u)).text_color(rgb(0x8a8d96)).child(self.status.clone()))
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
                            .child(button("send", "Send", ACCENT).on_click(cx.listener(|v, _, window, cx| v.input.update(cx, |i, cx| i.submit(window, cx))))),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8. * u))
                            .child(
                                button("mic", "Hold to talk", if rec { REC } else { ACCENT })
                                    .flex_1()
                                    .on_mouse_down(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_down(cx)))
                                    .on_mouse_up(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_up(cx)))
                                    .on_mouse_up_out(MouseButton::Left, cx.listener(|v, _, _, cx| v.mic_up(cx))),
                            )
                            .child(
                                button("hf", "Hands-free", if hf { REC } else { PANEL })
                                    .border_1()
                                    .border_color(rgb(if hf { REC } else { 0x333333 }))
                                    .on_click(cx.listener(|v, _, _, cx| v.toggle_hands_free(cx))),
                            ),
                    ),
            )
    }
}

fn relative_w(f: f32) -> gpui::DefiniteLength {
    gpui::relative(f)
}
