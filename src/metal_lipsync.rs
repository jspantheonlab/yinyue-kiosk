//! Pure-Rust Candle Metal GPU / CPU Wav2Lip lip-sync inference for iOS (iPhone 15 Pro Max / iPhone Duo)
//! and Apple Silicon macOS. Loads BN-folded FP16 `models/wav2lip_gan.safetensors` (102 tensors, ~69 MB)
//! with exact numerical parity to our retrained younger-age 銀月 PyTorch checkpoint.
use crate::lipsync::S;
use crate::mel::MelCol;
use anyhow::{Context, Result};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{conv2d, conv_transpose2d, ops, Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig, VarBuilder};
use image::{imageops, RgbImage};

pub const DEFAULT_W2L_SAFETENSORS: &str = "models/wav2lip_gan.safetensors";

struct ConvBlock {
    conv: Conv2d,
    residual: bool,
    stride_hw: (usize, usize),
}

impl ConvBlock {
    fn load(vb: VarBuilder, cin: usize, cout: usize, k: usize, stride_hw: (usize, usize), pad: usize, residual: bool) -> Result<Self> {
        // Candle Conv2dConfig supports square strides; for asymmetric audio strides (3,1) and (3,2)
        // we convolve at stride 1 and subsample the exact output coordinates (mathematically identical).
        let cfg = Conv2dConfig {
            padding: pad,
            stride: if stride_hw.0 == stride_hw.1 { stride_hw.0 } else { 1 },
            dilation: 1,
            groups: 1,
            cudnn_fwd_algo: None,
        };
        let conv = conv2d(cin, cout, k, cfg, vb)?;
        Ok(Self { conv, residual, stride_hw })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let mut y = self.conv.forward(x)?;
        if self.stride_hw.0 != self.stride_hw.1 {
            let (sh, sw) = self.stride_hw;
            let h = y.dim(2)?;
            let w = y.dim(3)?;
            if sh > 1 {
                let idx: Vec<u32> = (0..h).step_by(sh).map(|i| i as u32).collect();
                let t = Tensor::from_vec(idx, (h.div_ceil(sh),), y.device())?;
                y = y.index_select(&t, 2)?;
            }
            if sw > 1 {
                let idx: Vec<u32> = (0..w).step_by(sw).map(|i| i as u32).collect();
                let t = Tensor::from_vec(idx, (w.div_ceil(sw),), y.device())?;
                y = y.index_select(&t, 3)?;
            }
        }
        if self.residual {
            y = (y + x)?;
        }
        y.relu()
    }
}

struct DeconvBlock {
    deconv: ConvTranspose2d,
}

impl DeconvBlock {
    fn load(vb: VarBuilder, cin: usize, cout: usize, k: usize, stride: usize, pad: usize, out_pad: usize) -> Result<Self> {
        let cfg = ConvTranspose2dConfig { padding: pad, output_padding: out_pad, stride, dilation: 1 };
        let deconv = conv_transpose2d(cin, cout, k, cfg, vb)?;
        Ok(Self { deconv })
    }

    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        self.deconv.forward(x)?.relu()
    }
}

pub struct MetalWav2Lip {
    device: Device,
    face_enc: [Vec<ConvBlock>; 7],
    audio_enc: Vec<ConvBlock>,
    dec0: ConvBlock,
    dec_up: Vec<(DeconvBlock, Vec<ConvBlock>)>,
    out0: ConvBlock,
    out1: Conv2d,
}

impl MetalWav2Lip {
    pub fn new(safetensors_path: &str) -> Result<Self> {
        let _guard = crate::metal::METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device = crate::metal::metal_device();
        // SAFETY: safetensors file is read-only static weights.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[safetensors_path], DType::F32, &device)
                .with_context(|| format!("loading Wav2Lip safetensors {safetensors_path}"))?
        };

        let cb = |name: &str, ci, co, k, s, p, res| ConvBlock::load(vb.pp(name), ci, co, k, s, p, res);

        let face_enc = [
            vec![cb("face_enc.0.0", 6, 16, 7, (1, 1), 3, false)?],
            vec![
                cb("face_enc.1.0", 16, 32, 3, (2, 2), 1, false)?,
                cb("face_enc.1.1", 32, 32, 3, (1, 1), 1, true)?,
                cb("face_enc.1.2", 32, 32, 3, (1, 1), 1, true)?,
            ],
            vec![
                cb("face_enc.2.0", 32, 64, 3, (2, 2), 1, false)?,
                cb("face_enc.2.1", 64, 64, 3, (1, 1), 1, true)?,
                cb("face_enc.2.2", 64, 64, 3, (1, 1), 1, true)?,
                cb("face_enc.2.3", 64, 64, 3, (1, 1), 1, true)?,
            ],
            vec![
                cb("face_enc.3.0", 64, 128, 3, (2, 2), 1, false)?,
                cb("face_enc.3.1", 128, 128, 3, (1, 1), 1, true)?,
                cb("face_enc.3.2", 128, 128, 3, (1, 1), 1, true)?,
            ],
            vec![
                cb("face_enc.4.0", 128, 256, 3, (2, 2), 1, false)?,
                cb("face_enc.4.1", 256, 256, 3, (1, 1), 1, true)?,
                cb("face_enc.4.2", 256, 256, 3, (1, 1), 1, true)?,
            ],
            vec![
                cb("face_enc.5.0", 256, 512, 3, (2, 2), 1, false)?,
                cb("face_enc.5.1", 512, 512, 3, (1, 1), 1, true)?,
            ],
            vec![
                cb("face_enc.6.0", 512, 512, 3, (1, 1), 0, false)?,
                cb("face_enc.6.1", 512, 512, 1, (1, 1), 0, false)?,
            ],
        ];

        let audio_enc = vec![
            cb("audio_enc.0", 1, 32, 3, (1, 1), 1, false)?,
            cb("audio_enc.1", 32, 32, 3, (1, 1), 1, true)?,
            cb("audio_enc.2", 32, 32, 3, (1, 1), 1, true)?,
            cb("audio_enc.3", 32, 64, 3, (3, 1), 1, false)?,
            cb("audio_enc.4", 64, 64, 3, (1, 1), 1, true)?,
            cb("audio_enc.5", 64, 64, 3, (1, 1), 1, true)?,
            cb("audio_enc.6", 64, 128, 3, (3, 3), 1, false)?,
            cb("audio_enc.7", 128, 128, 3, (1, 1), 1, true)?,
            cb("audio_enc.8", 128, 128, 3, (1, 1), 1, true)?,
            cb("audio_enc.9", 128, 256, 3, (3, 2), 1, false)?,
            cb("audio_enc.10", 256, 256, 3, (1, 1), 1, true)?,
            cb("audio_enc.11", 256, 512, 3, (1, 1), 0, false)?,
            cb("audio_enc.12", 512, 512, 1, (1, 1), 0, false)?,
        ];

        let dec0 = cb("face_dec.0.0", 512, 512, 1, (1, 1), 0, false)?;
        let dec_up = vec![
            (
                DeconvBlock::load(vb.pp("face_dec.1.0"), 1024, 512, 3, 1, 0, 0)?,
                vec![cb("face_dec.1.1", 512, 512, 3, (1, 1), 1, true)?],
            ),
            (
                DeconvBlock::load(vb.pp("face_dec.2.0"), 1024, 512, 3, 2, 1, 1)?,
                vec![
                    cb("face_dec.2.1", 512, 512, 3, (1, 1), 1, true)?,
                    cb("face_dec.2.2", 512, 512, 3, (1, 1), 1, true)?,
                ],
            ),
            (
                DeconvBlock::load(vb.pp("face_dec.3.0"), 768, 384, 3, 2, 1, 1)?,
                vec![
                    cb("face_dec.3.1", 384, 384, 3, (1, 1), 1, true)?,
                    cb("face_dec.3.2", 384, 384, 3, (1, 1), 1, true)?,
                ],
            ),
            (
                DeconvBlock::load(vb.pp("face_dec.4.0"), 512, 256, 3, 2, 1, 1)?,
                vec![
                    cb("face_dec.4.1", 256, 256, 3, (1, 1), 1, true)?,
                    cb("face_dec.4.2", 256, 256, 3, (1, 1), 1, true)?,
                ],
            ),
            (
                DeconvBlock::load(vb.pp("face_dec.5.0"), 320, 128, 3, 2, 1, 1)?,
                vec![
                    cb("face_dec.5.1", 128, 128, 3, (1, 1), 1, true)?,
                    cb("face_dec.5.2", 128, 128, 3, (1, 1), 1, true)?,
                ],
            ),
            (
                DeconvBlock::load(vb.pp("face_dec.6.0"), 160, 64, 3, 2, 1, 1)?,
                vec![
                    cb("face_dec.6.1", 64, 64, 3, (1, 1), 1, true)?,
                    cb("face_dec.6.2", 64, 64, 3, (1, 1), 1, true)?,
                ],
            ),
        ];

        let out0 = cb("out.0", 80, 32, 3, (1, 1), 1, false)?;
        let out1 = conv2d(32, 3, 1, Conv2dConfig::default(), vb.pp("out.1"))?;

        let me = Self { device, face_enc, audio_enc, dec0, dec_up, out0, out1 };
        // Warm Metal kernels once at startup with a single dummy frame.
        let a0 = Tensor::zeros((1, 1, 80, 16), DType::F32, &me.device)?;
        let f0 = Tensor::zeros((1, 6, S, S), DType::F32, &me.device)?;
        let _ = me.forward(&a0, &f0)?;
        Ok(me)
    }

    pub fn forward(&self, audio: &Tensor, face: &Tensor) -> candle_core::Result<Tensor> {
        let mut ae = audio.clone();
        for blk in &self.audio_enc {
            ae = blk.forward(&ae)?;
        }

        let mut feats = Vec::with_capacity(7);
        let mut x = face.clone();
        for stage in &self.face_enc {
            for blk in stage {
                x = blk.forward(&x)?;
            }
            feats.push(x.clone());
        }

        let mut x = self.dec0.forward(&ae)?;
        x = Tensor::cat(&[&x, &feats.pop().unwrap()], 1)?;
        for (deconv, res_blocks) in &self.dec_up {
            x = deconv.forward(&x)?;
            for blk in res_blocks {
                x = blk.forward(&x)?;
            }
            x = Tensor::cat(&[&x, &feats.pop().unwrap()], 1)?;
        }

        let x = self.out0.forward(&x)?;
        ops::sigmoid(&self.out1.forward(&x)?)
    }

    /// Run a batch of face crops + 16-col mel windows on Apple Metal GPU, returning 96x96 RGB mouth crops.
    pub fn infer_crops(&self, faces: &[&RgbImage], mels: &[&[MelCol]]) -> Result<Vec<RgbImage>> {
        let n = faces.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut a_buf = vec![0.0f32; n * 80 * 16];
        let mut f_buf = vec![0.0f32; n * 6 * S * S];
        for (i, (&face, &mel)) in faces.iter().zip(mels).enumerate() {
            let a_dst = &mut a_buf[i * 80 * 16..(i + 1) * 80 * 16];
            for (t, col) in mel.iter().enumerate() {
                for m in 0..80 {
                    a_dst[m * 16 + t] = col[m];
                }
            }
            let resized = imageops::resize(face, S as u32, S as u32, imageops::FilterType::Triangle);
            let f_dst = &mut f_buf[i * 6 * S * S..(i + 1) * 6 * S * S];
            for (x, y, p) in resized.enumerate_pixels() {
                for c in 0..3 {
                    let v = p[2 - c] as f32 / 255.0; // RGB -> BGR
                    let idx = (y as usize) * S + x as usize;
                    f_dst[(3 + c) * S * S + idx] = v;
                    if (y as usize) < S / 2 {
                        f_dst[c * S * S + idx] = v;
                    }
                }
            }
        }

        let _guard = crate::metal::METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let a_t = Tensor::from_vec(a_buf, (n, 1, 80, 16), &self.device)?;
        let f_t = Tensor::from_vec(f_buf, (n, 6, S, S), &self.device)?;
        let out = self.forward(&a_t, &f_t)?.to_device(&Device::Cpu)?;
        let raw = out.flatten_all()?.to_vec1::<f32>()?;

        let mut imgs = Vec::with_capacity(n);
        for i in 0..n {
            let ch = &raw[i * 3 * S * S..(i + 1) * 3 * S * S];
            let mut img = RgbImage::new(S as u32, S as u32);
            for y in 0..S {
                for x in 0..S {
                    let j = y * S + x;
                    let px = |c: usize| (ch[c * S * S + j].clamp(0.0, 1.0) * 255.0) as u8;
                    img.put_pixel(x as u32, y as u32, image::Rgb([px(2), px(1), px(0)])); // BGR -> RGB
                }
            }
            imgs.push(img);
        }
        Ok(imgs)
    }

    pub fn device_name(&self) -> &'static str {
        if self.device.is_metal() { "Metal" } else { "CPU" }
    }
}
