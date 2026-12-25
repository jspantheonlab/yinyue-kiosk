//! Pure-Rust Candle Metal GPU / CPU offline Whisper speech recognition for iOS (iPhone 15 Pro Max / iPhone Duo).
//! Runs multilingual `openai/whisper-tiny` (safetensors, ~150 MB) completely offline with zero OpenVINO dependency.
use anyhow::{Context, Result};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as m, audio, model::Whisper};
use std::path::Path;
use tokenizers::Tokenizer;

pub const DEFAULT_WHISPER_DIR: &str = "models/whisper-tiny";

pub struct MetalAsr {
    model: Whisper,
    tokenizer: Tokenizer,
    mel_filters: Vec<f32>,
    device: Device,
    sot: u32,
    zh: u32,
    transcribe: u32,
    no_timestamps: u32,
    eot: u32,
    suppress: Vec<u32>,
}

/// Exact Slaney-normalized Whisper mel filterbank (`sr=16000, n_fft=400, n_mels=80`) in pure Rust.
fn whisper_mel_filters(n_mels: usize) -> Vec<f32> {
    let n_freqs = m::N_FFT / 2 + 1;
    let hz_to_mel = |f: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |mel: f64| -> f64 {
        let f_sp = 200.0 / 3.0;
        let min_log_hz = 1000.0;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = (6.4f64).ln() / 27.0;
        if mel >= min_log_mel {
            min_log_hz * (logstep * (mel - min_log_mel)).exp()
        } else {
            f_sp * mel
        }
    };
    let (m_lo, m_hi) = (hz_to_mel(0.0), hz_to_mel(m::SAMPLE_RATE as f64 / 2.0));
    let freqs: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(m_lo + (m_hi - m_lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let fft_freqs: Vec<f64> = (0..n_freqs).map(|b| b as f64 * m::SAMPLE_RATE as f64 / m::N_FFT as f64).collect();
    let mut out = vec![0.0f32; n_mels * n_freqs];
    for i in 0..n_mels {
        let enorm = 2.0 / (freqs[i + 2] - freqs[i]);
        for (b, &hz) in fft_freqs.iter().enumerate() {
            let lower = (hz - freqs[i]) / (freqs[i + 1] - freqs[i]);
            let upper = (freqs[i + 2] - hz) / (freqs[i + 2] - freqs[i + 1]);
            out[i * n_freqs + b] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    out
}

impl MetalAsr {
    pub fn new(dir: &str) -> Result<Self> {
        let _guard = crate::metal::METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device = crate::metal::metal_device();
        let root = Path::new(dir);
        let cfg_str = std::fs::read_to_string(root.join("config.json"))
            .with_context(|| format!("reading {dir}/config.json"))?;
        let config: m::Config = serde_json::from_str(&cfg_str).context("parsing whisper config.json")?;
        let tokenizer = Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("loading {dir}/tokenizer.json: {e}"))?;
        let weights = root.join("model.safetensors");
        // SAFETY: read-only model weights
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &device)
                .with_context(|| format!("loading {}", weights.display()))?
        };
        let model = Whisper::load(&vb, config.clone()).context("loading Candle Whisper model")?;
        let tok_id = |s: &str| tokenizer.token_to_id(s).with_context(|| format!("missing Whisper token {s}"));
        let sot = tok_id(m::SOT_TOKEN)?;
        let zh = tok_id("<|zh|>")?;
        let transcribe = tok_id(m::TRANSCRIBE_TOKEN)?;
        let no_timestamps = tok_id(m::NO_TIMESTAMPS_TOKEN)?;
        let eot = tok_id(m::EOT_TOKEN)?;
        let suppress: Vec<u32> = m::NO_SPEECH_TOKENS
            .iter()
            .filter_map(|s| tokenizer.token_to_id(s))
            .collect();
        let mel_filters = whisper_mel_filters(config.num_mel_bins);
        Ok(Self { model, tokenizer, mel_filters, device, sot, zh, transcribe, no_timestamps, eot, suppress })
    }

    /// Transcribe 16 kHz mono PCM to Mandarin Chinese / English text offline on Apple Metal GPU.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        if pcm.len() < 1600 {
            return Ok(String::new());
        }
        let _guard = crate::metal::METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        self.model.reset_kv_cache();

        // Pad/truncate to Whisper's 30 s window (exact 3000 mel frames expected by encoder positional embeddings).
        let mut padded = vec![0.0f32; m::N_SAMPLES];
        let take = pcm.len().min(m::N_SAMPLES);
        padded[..take].copy_from_slice(&pcm[..take]);
        let mel = audio::pcm_to_mel(&self.model.config, &padded, &self.mel_filters);
        let n_mels = self.model.config.num_mel_bins;
        let n_frames = mel.len() / n_mels;
        let mel_t = Tensor::from_vec(mel, (1, n_mels, n_frames), &self.device)?
            .narrow(2, 0, n_frames.min(m::N_FRAMES))?;

        let audio_features = self.model.encoder.forward(&mel_t, true)?;
        let mut tokens = vec![self.sot, self.zh, self.transcribe, self.no_timestamps];
        let max_len = self.model.config.max_target_positions.min(128);

        for _step in 0..max_len {
            let inp = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            // Pass flush_kv_cache=true because we feed the full token prefix so positional embeddings start at 0.
            let ys = self.model.decoder.forward(&inp, &audio_features, true)?;
            let seq_len = ys.dim(1)?;
            let logits = self.model.decoder.final_linear(&ys.i((..1, seq_len - 1..))?)?.i(0)?.i(0)?;
            let mut scores = logits.to_device(&Device::Cpu)?.to_vec1::<f32>()?;
            for &id in &self.suppress {
                if let Some(v) = scores.get_mut(id as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            let next = scores
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(self.eot, |(i, _)| i as u32);
            if next == self.eot || tokens.len() >= max_len {
                break;
            }
            tokens.push(next);
        }

        let text = self
            .tokenizer
            .decode(&tokens[4..], true)
            .map_err(|e| anyhow::anyhow!("whisper decode: {e}"))?;
        Ok(text.trim().to_string())
    }
}
