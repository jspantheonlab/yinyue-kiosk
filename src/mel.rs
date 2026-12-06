//! Streaming port of Wav2Lip's `audio.melspectrogram` (16 kHz, 80 mels, hop 200 = 80 cols/s).
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::Arc;

pub const SR: u32 = 16_000;
const N_FFT: usize = 800;
const HOP: usize = 200;
const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1;

pub type MelCol = [f32; N_MELS];

pub struct MelStream {
    x: Vec<f32>, // pre-emphasised signal so far
    last_raw: f32,
    pub cols: Vec<MelCol>,
    basis: Vec<[f32; N_BINS]>,
    window: Vec<f32>,
    fft: Arc<dyn Fft<f32>>,
}

impl MelStream {
    pub fn new() -> Self {
        let window = (0..N_FFT)
            .map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos())
            .collect();
        Self {
            x: Vec::new(),
            last_raw: 0.0,
            cols: Vec::new(),
            basis: mel_basis(),
            window,
            fft: FftPlanner::new().plan_fft_forward(N_FFT),
        }
    }

    /// Append mono 16 kHz samples in [-1, 1] and compute every column that no longer depends on future audio.
    pub fn push(&mut self, pcm: &[f32]) {
        for &s in pcm {
            self.x.push(s - 0.97 * self.last_raw);
            self.last_raw = s;
        }
        // column c is centred on c*HOP and needs samples up to c*HOP + N_FFT/2
        while self.cols.len() * HOP + N_FFT / 2 <= self.x.len() {
            self.compute_col(self.cols.len());
        }
    }

    /// End of utterance: emit the trailing columns using reflect padding, like librosa center=True.
    pub fn finish(&mut self) {
        let total = 1 + self.x.len() / HOP;
        while self.cols.len() < total {
            self.compute_col(self.cols.len());
        }
    }

    fn compute_col(&mut self, c: usize) {
        let n = self.x.len() as isize;
        let mut buf: Vec<Complex32> = (0..N_FFT)
            .map(|k| {
                let mut i = (c * HOP + k) as isize - (N_FFT / 2) as isize;
                if i < 0 {
                    i = -i; // reflect at start
                }
                if i >= n {
                    i = 2 * (n - 1) - i; // reflect at end (only reached in finish)
                }
                let v = self.x.get(i.max(0) as usize).copied().unwrap_or(0.0);
                Complex32::new(v * self.window[k], 0.0)
            })
            .collect();
        self.fft.process(&mut buf);
        let mut col = [0f32; N_MELS];
        for (m, w) in self.basis.iter().enumerate() {
            let e: f32 = w.iter().zip(&buf).map(|(w, b)| w * b.norm()).sum();
            let db = 20.0 * e.max(1e-5).log10() - 20.0;
            col[m] = (8.0 * ((db + 100.0) / 100.0) - 4.0).clamp(-4.0, 4.0);
        }
        self.cols.push(col);
    }
}

// librosa.filters.mel(sr=16000, n_fft=800, n_mels=80, fmin=55, fmax=7600), slaney scale + norm
fn mel_basis() -> Vec<[f32; N_BINS]> {
    let hz_to_mel = |f: f64| if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0) };
    let mel_to_hz = |m: f64| if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * ((m - 15.0) * 6.4f64.ln() / 27.0).exp() };
    let (lo, hi) = (hz_to_mel(55.0), hz_to_mel(7600.0));
    let f: Vec<f64> = (0..N_MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64)).collect();
    (0..N_MELS)
        .map(|i| {
            let mut row = [0f32; N_BINS];
            let enorm = 2.0 / (f[i + 2] - f[i]);
            for (b, r) in row.iter_mut().enumerate() {
                let hz = b as f64 * SR as f64 / N_FFT as f64;
                let lower = (hz - f[i]) / (f[i + 1] - f[i]);
                let upper = (f[i + 2] - hz) / (f[i + 2] - f[i + 1]);
                *r = (lower.min(upper).max(0.0) * enorm) as f32;
            }
            row
        })
        .collect()
}

/// Wav2Lip's per-video-frame mel window: 16 columns starting at int(i * 80 / fps).
pub fn frame_start(i: usize, fps: usize) -> usize {
    i * 80 / fps
}
