//! SenseVoiceSmall INT8 ASR via OpenVINO C API: Kaldi 80-mel FBank + LFR(7,6) + CMVN -> CTC greedy decode.
//! ~10x faster than Whisper-small on CPU (~80-150 ms per utterance) with strong Mandarin/English/Cantonese accuracy
//! and built-in punctuation. Falls back cleanly to Whisper when `models/sensevoice-small-int8-ov` is absent.
use crate::ov;
use anyhow::{bail, Context, Result};
use openvino::{ElementType, Shape, Tensor};
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::path::Path;
use std::sync::{Arc, OnceLock};

const SR: usize = 16_000;
const FRAME_LEN: usize = 400; // 25 ms
const FRAME_SHIFT: usize = 160; // 10 ms
const N_FFT: usize = 512;
const N_BINS: usize = N_FFT / 2 + 1;
const N_MELS: usize = 80;
const LFR_M: usize = 7;
const LFR_N: usize = 6;
const FEAT_DIM: usize = N_MELS * LFR_M; // 560

struct FbankPlan {
    window: [f32; FRAME_LEN],
    mel: Vec<(usize, Vec<f32>)>, // sparse (start_bin, weights) per mel filter
    fft: Arc<dyn Fft<f32>>,
    scratch_len: usize,
}

static FBANK: OnceLock<FbankPlan> = OnceLock::new();

fn fbank_plan() -> &'static FbankPlan {
    FBANK.get_or_init(|| {
        // Kaldi Hamming window: 0.54 - 0.46 * cos(2*pi*n / (N-1))
        let mut window = [0f32; FRAME_LEN];
        for (n, w) in window.iter_mut().enumerate() {
            *w = 0.54 - 0.46 * (2.0 * std::f32::consts::PI * n as f32 / (FRAME_LEN - 1) as f32).cos();
        }
        // Kaldi HTK mel filterbank: 20 Hz..8000 Hz, triangular peak = 1.0
        let hz_to_mel = |f: f64| 1127.0 * (1.0 + f / 700.0).ln();
        let mel_to_hz = |m: f64| 700.0 * ((m / 1127.0).exp() - 1.0);
        let (lo, hi) = (hz_to_mel(20.0), hz_to_mel(SR as f64 / 2.0));
        let pts: Vec<f64> = (0..=N_MELS + 1)
            .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64))
            .collect();
        let bin_hz = SR as f64 / N_FFT as f64;
        let mel = (0..N_MELS)
            .map(|m| {
                let (fl, fc, fr) = (pts[m], pts[m + 1], pts[m + 2]);
                let mut start = N_BINS;
                let mut weights = Vec::new();
                for k in 0..N_BINS {
                    let f = k as f64 * bin_hz;
                    let w = if f > fl && f <= fc {
                        (f - fl) / (fc - fl)
                    } else if f > fc && f < fr {
                        (fr - f) / (fr - fc)
                    } else {
                        0.0
                    };
                    if w > 0.0 {
                        if start == N_BINS {
                            start = k;
                        }
                        weights.push(w as f32);
                    }
                }
                (if start == N_BINS { 0 } else { start }, weights)
            })
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(N_FFT);
        let scratch_len = fft.get_inplace_scratch_len();
        FbankPlan { window, mel, fft, scratch_len }
    })
}

fn compute_lfr_cmvn(pcm: &[f32], add_shift: &[f32], rescale: &[f32]) -> (Vec<f32>, usize) {
    if pcm.len() < FRAME_LEN {
        return (Vec::new(), 0);
    }
    let plan = fbank_plan();
    let n_frames = 1 + (pcm.len() - FRAME_LEN) / FRAME_SHIFT;
    let mut fbank = vec![0f32; n_frames * N_MELS];
    let mut buf = vec![Complex32::default(); N_FFT];
    let mut scratch = vec![Complex32::default(); plan.scratch_len];
    let mut power = [0f32; N_BINS];
    let mut frame = [0f32; FRAME_LEN];

    for t in 0..n_frames {
        let off = t * FRAME_SHIFT;
        // FunASR WavFrontend scales float [-1, 1] to int16 [-32768, 32768] before Kaldi FBank.
        let mut mean = 0.0f32;
        for i in 0..FRAME_LEN {
            let v = pcm[off + i] * 32768.0;
            frame[i] = v;
            mean += v;
        }
        mean /= FRAME_LEN as f32;
        for v in &mut frame {
            *v -= mean;
        }
        // Preemphasis 0.97 backwards in-place
        for i in (1..FRAME_LEN).rev() {
            frame[i] -= 0.97 * frame[i - 1];
        }
        frame[0] *= 0.03;

        for i in 0..FRAME_LEN {
            buf[i] = Complex32::new(frame[i] * plan.window[i], 0.0);
        }
        for c in &mut buf[FRAME_LEN..] {
            *c = Complex32::default();
        }
        plan.fft.process_with_scratch(&mut buf, &mut scratch);
        for (p, c) in power.iter_mut().zip(&buf[..N_BINS]) {
            *p = c.norm_sqr();
        }
        let row = &mut fbank[t * N_MELS..(t + 1) * N_MELS];
        for (m, (start, weights)) in plan.mel.iter().enumerate() {
            let mut e = 0.0f32;
            for (k, &w) in weights.iter().enumerate() {
                e += w * power[*start + k];
            }
            row[m] = e.max(1.1920929e-7).ln();
        }
    }

    // LFR: prepend (LFR_M - 1)/2 copies of frame 0, then take LFR_M frames every LFR_N steps.
    let left_pad = (LFR_M - 1) / 2;
    let total = n_frames + left_pad;
    let t_lfr = n_frames.div_ceil(LFR_N);
    let mut out = vec![0f32; t_lfr * FEAT_DIM];
    for i in 0..t_lfr {
        let base = i * LFR_N;
        let dst = &mut out[i * FEAT_DIM..(i + 1) * FEAT_DIM];
        for m in 0..LFR_M {
            let idx = (base + m).min(total - 1);
            let src_frame = idx.saturating_sub(left_pad);
            let src = &fbank[src_frame * N_MELS..(src_frame + 1) * N_MELS];
            let d = &mut dst[m * N_MELS..(m + 1) * N_MELS];
            for k in 0..N_MELS {
                let j = m * N_MELS + k;
                d[k] = (src[k] + add_shift[j]) * rescale[j];
            }
        }
    }
    (out, t_lfr)
}

fn parse_cmvn(path: &Path) -> Result<(Vec<f32>, Vec<f32>)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut vecs = Vec::new();
    for line in text.lines() {
        if line.contains("LearnRateCoef") {
            if let (Some(l), Some(r)) = (line.find('['), line.rfind(']')) {
                let nums: Vec<f32> = line[l + 1..r]
                    .split_whitespace()
                    .map(|s| s.parse::<f32>())
                    .collect::<std::result::Result<_, _>>()
                    .context("parsing am.mvn floats")?;
                if nums.len() == FEAT_DIM {
                    vecs.push(nums);
                }
            }
        }
    }
    anyhow::ensure!(vecs.len() >= 2, "{}: expected 2x{FEAT_DIM} CMVN vectors", path.display());
    Ok((vecs.remove(0), vecs.remove(0)))
}

fn parse_tokens(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut tokens = Vec::new();
    for line in text.lines() {
        let Some((tok, id_s)) = line.rsplit_once(' ') else { continue };
        let Ok(id) = id_s.trim().parse::<usize>() else { continue };
        if id >= tokens.len() {
            tokens.resize(id + 1, String::new());
        }
        tokens[id] = tok.to_string();
    }
    anyhow::ensure!(!tokens.is_empty(), "{}: empty vocab", path.display());
    Ok(tokens)
}

fn clean_sensevoice_text(raw: &str) -> String {
    // Strip SenseVoice metadata tokens like <|zh|><|NEUTRAL|><|Speech|><|withitn|>
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(start) = rest.find("<|") {
        out.push_str(&rest[..start]);
        if let Some(end) = rest[start..].find("|>") {
            rest = &rest[start + end + 2..];
        } else {
            break;
        }
    }
    out.push_str(rest);
    out.replace('\u{2581}', " ").split_whitespace().collect::<Vec<_>>().join(" ")
}

fn language_id(lang: &str) -> i32 {
    match lang.trim().to_ascii_lowercase().as_str() {
        "zh" | "chinese" => 3,
        "en" | "english" => 4,
        "yue" | "cantonese" => 7,
        "ja" | "japanese" => 11,
        "ko" | "korean" => 12,
        _ => 0, // auto
    }
}

pub struct SenseVoice {
    req: ov::InferRequest,
    _model: ov::CompiledModel,
    add_shift: Vec<f32>,
    rescale: Vec<f32>,
    tokens: Vec<String>,
    lang_id: i32,
}

impl SenseVoice {
    pub fn is_model_dir(dir: &str) -> bool {
        let p = Path::new(dir);
        p.join("openvino_model.xml").is_file() && p.join("am.mvn").is_file() && p.join("tokens.txt").is_file()
    }

    pub fn new(dir: &str, device: &str, cache_dir: Option<&str>) -> Result<Self> {
        let p = Path::new(dir);
        let xml = p.join("openvino_model.xml");
        let (add_shift, rescale) = parse_cmvn(&p.join("am.mvn"))?;
        let tokens = parse_tokens(&p.join("tokens.txt"))?;
        let core = ov::Core::new()?;
        core.configure(device, cache_dir);
        let compiled = core.compile_model_from_file(xml.to_str().context("non-UTF8 path")?, device)?;
        let req = compiled.create_infer_request()?;
        let lang_id = language_id(&crate::env("ASR_LANG", "auto"));
        Ok(Self { req, _model: compiled, add_shift, rescale, tokens, lang_id })
    }

    /// Transcribe 16 kHz mono PCM in [-1, 1].
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        let (feats, t_lfr) = compute_lfr_cmvn(pcm, &self.add_shift, &self.rescale);
        if t_lfr == 0 {
            return Ok(String::new());
        }
        let mut speech = Tensor::new(ElementType::F32, &Shape::new(&[1, t_lfr as i64, FEAT_DIM as i64])?)?;
        speech.get_data_mut::<f32>()?.copy_from_slice(&feats);
        let mut lengths = Tensor::new(ElementType::I32, &Shape::new(&[1])?)?;
        lengths.get_data_mut::<i32>()?[0] = t_lfr as i32;
        let mut lang = Tensor::new(ElementType::I32, &Shape::new(&[1])?)?;
        lang.get_data_mut::<i32>()?[0] = self.lang_id;
        let mut norm = Tensor::new(ElementType::I32, &Shape::new(&[1])?)?;
        norm.get_data_mut::<i32>()?[0] = 14; // with ITN + punctuation

        self.req.set_tensor(c"speech", &speech)?;
        self.req.set_tensor(c"speech_lengths", &lengths)?;
        self.req.set_tensor(c"language", &lang)?;
        self.req.set_tensor(c"textnorm", &norm)?;
        self.req.infer()?;

        let out = self.req.get_output_tensor_by_index(0)?;
        let logits = out.as_f32()?;
        let vocab = self.tokens.len();
        if vocab == 0 || logits.len() < vocab {
            bail!("unexpected SenseVoice output length {}", logits.len());
        }
        let steps = logits.len() / vocab;
        let mut raw = String::new();
        let mut prev = 0usize;
        for t in 0..steps {
            let row = &logits[t * vocab..(t + 1) * vocab];
            let mut best_id = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = i;
                }
            }
            if best_id != 0 && best_id != prev {
                if let Some(tok) = self.tokens.get(best_id) {
                    raw.push_str(tok);
                }
            }
            prev = best_id;
        }
        Ok(clean_sensevoice_text(&raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_sensevoice_metadata_tags() {
        assert_eq!(
            clean_sensevoice_text("<|zh|><|NEUTRAL|><|Speech|><|withitn|>请问附近有什么好吃的餐厅推荐吗？"),
            "请问附近有什么好吃的餐厅推荐吗？"
        );
        assert_eq!(clean_sensevoice_text("<|en|><|HAPPY|>▁Hello▁world!"), "Hello world!");
    }

    #[test]
    fn sensevoice_transcribes_mandarin_question_fast() {
        let dir = "models/sensevoice-small-int8-ov";
        if !SenseVoice::is_model_dir(dir) || !Path::new("assets/question_zh.wav").is_file() {
            return;
        }
        let mut sv = SenseVoice::new(dir, "CPU", None).unwrap();
        let pcm = crate::decode_wav(&std::fs::read("assets/question_zh.wav").unwrap()).unwrap();
        let t0 = std::time::Instant::now();
        let txt = sv.transcribe(&pcm).unwrap();
        let dt = t0.elapsed().as_secs_f32();
        eprintln!("SenseVoiceSmall CPU: {dt:.3}s -> {txt}");
        assert!(txt.contains("餐厅") || txt.contains("好吃"), "unexpected transcript: {txt}");
        assert!(dt < 1.0, "expected sub-second CPU ASR, got {dt:.3}s");
    }
}
