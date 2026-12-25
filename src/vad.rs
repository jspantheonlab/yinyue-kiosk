//! Voice Activity Detection for hands-free mode: neural Silero VAD v5 (1.2 MB ONNX loaded via OpenVINO)
//! with automatic fallback to adaptive energy-RMS VAD when `models/silero_vad.onnx` is absent.
#[cfg(not(target_os = "ios"))]
use crate::ov;
#[cfg(not(target_os = "ios"))]
use anyhow::Result;
#[cfg(not(target_os = "ios"))]
use openvino::{ElementType, Shape, Tensor};
use std::collections::VecDeque;
#[cfg(not(target_os = "ios"))]
use std::path::Path;

pub const BLOCK: usize = 128; // 8 ms at 16 kHz (matches web AudioWorklet block size)
#[cfg(not(target_os = "ios"))]
const SILERO_WIN: usize = 512; // 32 ms at 16 kHz (4 blocks)
#[cfg(not(target_os = "ios"))]
const SILERO_CTX: usize = 64; // 4 ms context prefix required by Silero VAD v5
#[cfg(not(target_os = "ios"))]
const SILERO_STATE: usize = 2 * 1 * 128;

// Utterance framing in 8 ms blocks:
const PRE: usize = 38; // ~300 ms pre-roll before trigger
const MIN: usize = 44; // ~350 ms minimum speech length
const MAX: usize = 16_000 * 15 / BLOCK; // 15 s cap

// Energy RMS fallback thresholds (blocks of 8 ms):
const RMS_START: usize = 19; // 150 ms
const RMS_END: usize = 88; // 700 ms

// Neural Silero thresholds (32 ms windows -> faster, cleaner endpointing):
#[cfg(not(target_os = "ios"))]
const NEURAL_START: usize = 3; // 96 ms of speech starts utterance
#[cfg(not(target_os = "ios"))]
const NEURAL_END: usize = 13; // 416 ms of silence ends utterance (~280 ms faster than RMS!)
#[cfg(not(target_os = "ios"))]
const NEURAL_THRESH: f32 = 0.5;
#[cfg(not(target_os = "ios"))]
const NEURAL_NEG_THRESH: f32 = 0.35; // hysteresis prevents mid-word dropouts

pub enum VadOut {
    Started,
    Speech(Vec<f32>),
    TooShort,
}

#[cfg(not(target_os = "ios"))]
struct Silero {
    req: ov::InferRequest,
    _model: ov::CompiledModel,
    input: Tensor,
    state: Tensor,
    sr: ov::ScalarI64,
    ctx: [f32; SILERO_CTX],
    pending: Vec<f32>,
    last_speech: bool,
}

#[cfg(not(target_os = "ios"))]
impl Silero {
    fn load(path: &str, cache_dir: Option<&str>) -> Result<Self> {
        let core = ov::Core::new()?;
        core.configure("CPU", cache_dir);
        let model = core.compile_model_from_file(path, "CPU")?;
        let req = model.create_infer_request()?;
        let input = Tensor::new(ElementType::F32, &Shape::new(&[1, (SILERO_CTX + SILERO_WIN) as i64])?)?;
        let mut state = Tensor::new(ElementType::F32, &Shape::new(&[2, 1, 128])?)?;
        state.get_data_mut::<f32>()?.fill(0.0);
        let sr = ov::ScalarI64::new(16_000)?;
        Ok(Self {
            req,
            _model: model,
            input,
            state,
            sr,
            ctx: [0.0; SILERO_CTX],
            pending: Vec::with_capacity(SILERO_WIN),
            last_speech: false,
        })
    }

    fn reset(&mut self) {
        self.ctx.fill(0.0);
        self.pending.clear();
        self.last_speech = false;
        if let Ok(s) = self.state.get_data_mut::<f32>() {
            s.fill(0.0);
        }
    }

    /// Score one 512-sample (32 ms) 16 kHz chunk; returns speech probability in [0, 1].
    pub fn prob(&mut self, chunk512: &[f32]) -> Result<f32> {
        debug_assert_eq!(chunk512.len(), SILERO_WIN);
        let buf = self.input.get_data_mut::<f32>()?;
        buf[..SILERO_CTX].copy_from_slice(&self.ctx);
        buf[SILERO_CTX..].copy_from_slice(chunk512);
        self.ctx.copy_from_slice(&chunk512[SILERO_WIN - SILERO_CTX..]);
        self.req.set_tensor(c"input", &self.input)?;
        self.req.set_tensor(c"state", &self.state)?;
        self.req.set_raw_tensor(c"sr", &self.sr)?;
        self.req.infer()?;
        let out = self.req.get_tensor(c"output")?;
        let p = out.as_f32()?.first().copied().unwrap_or(0.0);
        let next = self.req.get_tensor(c"stateN")?;
        let ns = next.as_f32()?;
        if ns.len() == SILERO_STATE {
            self.state.get_data_mut::<f32>()?.copy_from_slice(ns);
        }
        Ok(p)
    }
}

pub struct Vad {
    #[cfg(not(target_os = "ios"))]
    silero: Option<Silero>,
    floor: f32,
    on: bool,
    voiced: usize,
    silent: usize,
    pre: VecDeque<[f32; BLOCK]>,
    buf: Vec<[f32; BLOCK]>,
}

impl Default for Vad {
    fn default() -> Self {
        Self::energy_only()
    }
}

impl Vad {
    pub fn energy_only() -> Self {
        Self {
            #[cfg(not(target_os = "ios"))]
            silero: None,
            floor: 0.003,
            on: false,
            voiced: 0,
            silent: 0,
            pre: VecDeque::with_capacity(PRE + 1),
            buf: Vec::new(),
        }
    }

    /// Try loading Silero VAD v5 from `VAD_MODEL` (default `models/silero_vad.xml`);
    /// falls back cleanly to adaptive energy-RMS VAD if absent, disabled (`VAD_MODEL=""`), or on iOS.
    pub fn auto(_cache_dir: Option<&str>) -> Self {
        #[cfg(not(target_os = "ios"))]
        {
            let path = crate::env("VAD_MODEL", "models/silero_vad.xml");
            if path.is_empty() || !Path::new(&path).is_file() {
                return Self::energy_only();
            }
            match Silero::load(&path, _cache_dir) {
                Ok(s) => {
                    crate::log!("vad: Silero VAD v5 loaded ({path})");
                    return Self { silero: Some(s), ..Self::energy_only() };
                }
                Err(e) => {
                    crate::log!("vad: Silero load failed ({e:#}); falling back to energy RMS");
                }
            }
        }
        Self::energy_only()
    }

    pub fn is_neural(&self) -> bool {
        #[cfg(not(target_os = "ios"))]
        {
            self.silero.is_some()
        }
        #[cfg(target_os = "ios")]
        {
            false
        }
    }

    pub fn reset(&mut self) {
        self.on = false;
        self.voiced = 0;
        self.silent = 0;
        self.pre.clear();
        self.buf.clear();
        #[cfg(not(target_os = "ios"))]
        if let Some(s) = &mut self.silero {
            s.reset();
        }
    }

    pub fn push(&mut self, b: &[f32; BLOCK]) -> Option<VadOut> {
        #[cfg(not(target_os = "ios"))]
        if self.silero.is_some() {
            return self.push_neural(b);
        }
        self.push_rms(b)
    }

    #[cfg(not(target_os = "ios"))]
    fn push_neural(&mut self, b: &[f32; BLOCK]) -> Option<VadOut> {
        if !self.on {
            self.pre.push_back(*b);
            if self.pre.len() > PRE {
                self.pre.pop_front();
            }
        } else {
            self.buf.push(*b);
        }
        let s = self.silero.as_mut().unwrap();
        s.pending.extend_from_slice(b);
        if s.pending.len() < SILERO_WIN {
            return None;
        }
        let chunk: [f32; SILERO_WIN] = s.pending[..SILERO_WIN].try_into().unwrap();
        s.pending.clear();
        let p = s.prob(&chunk).unwrap_or(0.0);
        let speech = if s.last_speech { p >= NEURAL_NEG_THRESH } else { p >= NEURAL_THRESH };
        s.last_speech = speech;

        if !self.on {
            self.voiced = if speech { self.voiced + 1 } else { 0 };
            if self.voiced >= NEURAL_START {
                self.on = true;
                self.buf = self.pre.drain(..).collect();
                self.silent = 0;
                return Some(VadOut::Started);
            }
            return None;
        }
        self.silent = if speech { 0 } else { self.silent + 1 };
        if self.silent >= NEURAL_END || self.buf.len() >= MAX {
            let silent_blocks = self.silent * (SILERO_WIN / BLOCK);
            let keep = (self.buf.len() + 12).saturating_sub(silent_blocks).min(self.buf.len());
            let mut speech_pcm = Vec::with_capacity(keep * BLOCK);
            for blk in &self.buf[..keep] {
                speech_pcm.extend_from_slice(blk);
            }
            self.reset();
            return Some(if keep >= MIN { VadOut::Speech(speech_pcm) } else { VadOut::TooShort });
        }
        None
    }

    fn push_rms(&mut self, b: &[f32; BLOCK]) -> Option<VadOut> {
        let rms = (b.iter().map(|s| s * s).sum::<f32>() / b.len() as f32).sqrt();
        let loud = rms > (self.floor * 3.0).max(0.01);
        if !self.on {
            self.pre.push_back(*b);
            if self.pre.len() > PRE {
                self.pre.pop_front();
            }
            if !loud {
                self.floor = 0.95 * self.floor + 0.05 * rms;
            }
            self.voiced = if loud { self.voiced + 1 } else { 0 };
            if self.voiced >= RMS_START {
                self.on = true;
                self.buf = self.pre.drain(..).collect();
                self.silent = 0;
                return Some(VadOut::Started);
            }
            return None;
        }
        self.buf.push(*b);
        self.silent = if loud { 0 } else { self.silent + 1 };
        if self.silent >= RMS_END || self.buf.len() >= MAX {
            let keep = (self.buf.len() + 12).saturating_sub(self.silent).min(self.buf.len());
            let mut speech_pcm = Vec::with_capacity(keep * BLOCK);
            for blk in &self.buf[..keep] {
                speech_pcm.extend_from_slice(blk);
            }
            self.reset();
            return Some(if keep >= MIN { VadOut::Speech(speech_pcm) } else { VadOut::TooShort });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_vad_detects_one_utterance() {
        let mut v = Vad::energy_only();
        let quiet = [0.001f32; BLOCK];
        let mut loud = [0f32; BLOCK];
        for (i, s) in loud.iter_mut().enumerate() {
            *s = if i % 2 == 0 { 0.2 } else { -0.2 };
        }
        let mut out = Vec::new();
        for _ in 0..50 {
            out.extend(v.push(&quiet));
        }
        for _ in 0..100 {
            out.extend(v.push(&loud));
        }
        for _ in 0..100 {
            out.extend(v.push(&quiet));
        }
        assert!(matches!(out[0], VadOut::Started));
        match &out[1] {
            VadOut::Speech(s) => assert!(s.len() >= 100 * BLOCK && s.len() < 160 * BLOCK, "{}", s.len()),
            _ => panic!("no speech"),
        }
        assert_eq!(out.len(), 2);
    }

    #[cfg(not(target_os = "ios"))]
    #[test]
    fn silero_vad_scores_silence_vs_real_speech() {
        if !Path::new("models/silero_vad.xml").is_file() || !Path::new("assets/question_zh.wav").is_file() {
            return; // skip in CI without downloaded models
        }
        let mut v = Vad::auto(None);
        assert!(v.is_neural());
        // Silence must not trigger
        let silence = [0.0f32; BLOCK];
        for _ in 0..80 {
            assert!(v.push(&silence).is_none());
        }
        // Real Mandarin speech + trailing silence must trigger Started -> Speech
        let pcm = crate::decode_wav(&std::fs::read("assets/question_zh.wav").unwrap()).unwrap();
        let mut started = false;
        let mut speech_len = 0usize;
        for chunk in pcm.chunks_exact(BLOCK) {
            let arr: [f32; BLOCK] = chunk.try_into().unwrap();
            match v.push(&arr) {
                Some(VadOut::Started) => started = true,
                Some(VadOut::Speech(s)) => speech_len = s.len(),
                _ => {}
            }
        }
        for _ in 0..120 {
            match v.push(&silence) {
                Some(VadOut::Started) => started = true,
                Some(VadOut::Speech(s)) => {
                    speech_len = s.len();
                    break;
                }
                _ => {}
            }
        }
        assert!(started, "Silero VAD should detect speech start in question_zh.wav");
        assert!(speech_len >= 16_000, "captured speech too short: {speech_len}");
    }
}
