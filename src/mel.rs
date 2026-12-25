//! Streaming port of Wav2Lip's `audio.melspectrogram` (16 kHz, 80 mels, hop 200 = 80 cols/s).
use rustfft::{num_complex::Complex32, Fft, FftPlanner};
use std::sync::{Arc, OnceLock};

pub const SR: u32 = 16_000;
const N_FFT: usize = 800;
const HOP: usize = 200;
const N_MELS: usize = 80;
const N_BINS: usize = N_FFT / 2 + 1;

pub type MelCol = [f32; N_MELS];

struct MelPlan {
    basis: Vec<[f32; N_BINS]>,
    window: [f32; N_FFT],
    fft: Arc<dyn Fft<f32>>,
}

static PLAN: OnceLock<MelPlan> = OnceLock::new();

fn plan() -> &'static MelPlan {
    PLAN.get_or_init(|| MelPlan {
        basis: mel_basis(),
        window: std::array::from_fn(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / N_FFT as f32).cos()),
        fft: FftPlanner::new().plan_fft_forward(N_FFT),
    })
}

pub struct MelStream {
    x: Vec<f32>, // pre-emphasised signal so far
    last_raw: f32,
    pub cols: Vec<MelCol>,
    fft_buf: Vec<Complex32>,
    fft_scratch: Vec<Complex32>,
}

impl MelStream {
    pub fn new() -> Self {
        let p = plan();
        Self {
            x: Vec::new(),
            last_raw: 0.0,
            cols: Vec::new(),
            fft_buf: vec![Complex32::new(0.0, 0.0); N_FFT],
            fft_scratch: vec![Complex32::new(0.0, 0.0); p.fft.get_inplace_scratch_len()],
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
        let p = plan();
        let n = self.x.len() as isize;
        for (k, dst) in self.fft_buf.iter_mut().enumerate() {
            let mut i = (c * HOP + k) as isize - (N_FFT / 2) as isize;
            if i < 0 {
                i = -i; // reflect at start
            }
            if i >= n {
                i = 2 * (n - 1) - i; // reflect at end (only reached in finish)
            }
            let v = self.x.get(i.max(0) as usize).copied().unwrap_or(0.0);
            *dst = Complex32::new(v * p.window[k], 0.0);
        }
        p.fft.process_with_scratch(&mut self.fft_buf, &mut self.fft_scratch);
        let mag: [f32; N_BINS] = std::array::from_fn(|k| self.fft_buf[k].norm());
        let mut col = [0f32; N_MELS];
        for (m, w) in p.basis.iter().enumerate() {
            let e: f32 = w.iter().zip(&mag).map(|(w, b)| w * b).sum();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_matches_oneshot_and_reference() {
        let pcm: Vec<f32> = (0..8137)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.4 * (2.0 * std::f32::consts::PI * 1000.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 2400.0 * t).sin()
            })
            .collect();

        let mut oneshot = MelStream::new();
        oneshot.push(&pcm);
        oneshot.finish();
        assert_eq!(oneshot.cols.len(), 1 + pcm.len() / HOP);

        for chunk_sz in [1600, 333, 17] {
            let mut streamed = MelStream::new();
            for c in pcm.chunks(chunk_sz) {
                streamed.push(c);
            }
            streamed.finish();
            assert_eq!(oneshot.cols, streamed.cols, "mismatch for chunk size {chunk_sz}");
        }

        // Exact check on silence: floor clamps every mel bin to -4.0
        let mut silent = MelStream::new();
        silent.push(&vec![0.0; 1600]);
        silent.finish();
        assert_eq!(silent.cols.len(), 9);
        assert!(silent.cols.iter().flatten().all(|&v| v == -4.0));

        // Direct DFT reference on an interior column of a pure 1 kHz tone (bin 50 = 1000 Hz)
        let tone: Vec<f32> = (0..1600).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SR as f32).sin()).collect();
        let mut m = MelStream::new();
        m.push(&tone);
        m.finish();
        let col = m.cols[4];
        let peak_bin = col.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert!((24..=26).contains(&peak_bin), "1 kHz peak landed on mel bin {peak_bin}");

        // Compare col 4 against an uncached direct DFT with pre-emphasis and Hann window
        let mut pre = Vec::with_capacity(tone.len());
        let mut prev = 0.0f32;
        for &s in &tone {
            pre.push(s - 0.97 * prev);
            prev = s;
        }
        let p = plan();
        let center = 4 * HOP;
        let windowed: Vec<f64> = (0..N_FFT)
            .map(|k| pre[center + k - N_FFT / 2] as f64 * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64).cos()))
            .collect();
        let mags: Vec<f32> = (0..N_BINS)
            .map(|b| {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (k, &v) in windowed.iter().enumerate() {
                    let ang = -2.0 * std::f64::consts::PI * (b * k) as f64 / N_FFT as f64;
                    re += v * ang.cos();
                    im += v * ang.sin();
                }
                re.hypot(im) as f32
            })
            .collect();
        for (band, w) in p.basis.iter().enumerate() {
            let e: f32 = w.iter().zip(&mags).map(|(w, b)| w * b).sum();
            let db = 20.0 * e.max(1e-5).log10() - 20.0;
            let expected = (8.0 * ((db + 100.0) / 100.0) - 4.0).clamp(-4.0, 4.0);
            assert!((col[band] - expected).abs() < 1e-4, "band {band}: got {}, expected {expected}", col[band]);
        }
        assert_eq!(frame_start(25, 25), 80);
    }
}
