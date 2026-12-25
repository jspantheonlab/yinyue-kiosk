//! Wav2Lip lip-sync engine (OpenVINO on desktop, pure-Rust Candle Metal on iOS):
//! avatar image or loop clip + streaming mel -> composited RGB frames.
use crate::mel::{frame_start, MelCol, MelStream};
#[cfg(not(target_os = "ios"))]
use crate::ov;
use anyhow::{Context, Result};
use image::{imageops, GenericImageView, RgbImage};
#[cfg(not(target_os = "ios"))]
use openvino::{ElementType, Shape, Tensor};

pub const FPS: usize = 25;
pub const S: usize = 96;
const BATCH: usize = 8;

/// A still image or a looping clip (frames kept JPEG-encoded: ~17 MB for 12 s of 720x960 instead of ~600 MB raw).
pub struct Avatar {
    frames: Vec<Vec<u8>>,
    alphas: Vec<Vec<u8>>, // optional grey JPEG cut-out masks, one per frame (transparent background)
    boxes: Vec<[u32; 4]>, // x1, y1, x2, y2 per frame
    pub size: (u32, u32),
    canvas: std::sync::OnceLock<Vec<Vec<u8>>>,
    faces: std::sync::OnceLock<Vec<RgbImage>>,
}

impl Avatar {
    /// Load avatar metadata (`{"image", "box"}` or `{"frames": "dir/%04d.jpg", "alpha"?, "count", "boxes"}`).
    pub fn load(json_path: &str) -> Result<Self> {
        let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(json_path)?)?;
        let dir = std::path::Path::new(json_path).parent().unwrap();
        let (frames, boxes): (Vec<Vec<u8>>, Vec<Vec<u32>>) = if let Some(pat) = meta["frames"].as_str() {
            let n = meta["count"].as_u64().context("count")? as usize;
            let files = (1..=n).map(|i| std::fs::read(dir.join(pat.replace("%04d", &format!("{i:04}"))))).collect::<std::io::Result<_>>()?;
            (files, serde_json::from_value(meta["boxes"].clone())?)
        } else {
            let img = image::open(dir.join(meta["image"].as_str().context("image")?))?.to_rgb8();
            (vec![crate::jpeg(&img)?], vec![serde_json::from_value(meta["box"].clone())?])
        };
        anyhow::ensure!(!frames.is_empty() && frames.len() == boxes.len(), "{json_path}: frames/boxes mismatch");
        let size = image::load_from_memory(&frames[0])?.dimensions();
        let alphas: Vec<Vec<u8>> = match meta["alpha"].as_str() {
            Some(pat) => (1..=frames.len()).map(|i| std::fs::read(dir.join(pat.replace("%04d", &format!("{i:04}"))))).collect::<std::io::Result<_>>()?,
            None => Vec::new(),
        };
        Ok(Self {
            frames,
            alphas,
            boxes: boxes.iter().map(|b| [b[0], b[1], b[2], b[3]]).collect(),
            size,
            canvas: Default::default(),
            faces: Default::default(),
        })
    }

    /// Grey JPEG cut-out mask of loop frame `i` (wraps), if the avatar has a transparent background.
    pub fn alpha(&self, i: usize) -> Option<&[u8]> {
        (!self.alphas.is_empty()).then(|| self.alphas[i % self.alphas.len()].as_slice())
    }

    /// Number of loop frames.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Face box of loop frame `i` (wraps).
    pub fn box_at(&self, i: usize) -> [u32; 4] {
        self.boxes[i % self.boxes.len()]
    }

    /// JPEG of loop frame `i` (wraps).
    pub fn jpeg(&self, i: usize) -> &[u8] {
        &self.frames[i % self.frames.len()]
    }

    /// Picture size as streamed: even width, and height a multiple of 8 when alpha is present
    /// (the mask strip is h/4 below the picture, so h + h/4 = 5*(h/4) stays even for H.264 YUV420).
    pub fn pic_size(&self) -> (u32, u32) {
        let h_mask = if self.alphas.is_empty() { !1 } else { !7 };
        (self.size.0 & !1, self.size.1 & h_mask)
    }

    /// Stream frame size: the picture, plus the mask strip below it with alpha.
    pub fn canvas_size(&self) -> (u32, u32) {
        let (w, h) = self.pic_size();
        (w, if self.alphas.is_empty() { h } else { h + h / 4 })
    }

    /// Cropped face box of loop frame `i` (wraps). Decoded in parallel on first use directly from JPEG,
    /// without building the full 2K stream canvas (~15 MB vs ~680 MB).
    pub fn face_crop(&self, i: usize) -> &RgbImage {
        &self.faces.get_or_init(|| self.build_faces().expect("avatar frames must decode"))[i % self.frames.len()]
    }

    fn build_faces(&self) -> Result<Vec<RgbImage>> {
        let n = self.frames.len();
        let per = n.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let mut out = vec![RgbImage::new(0, 0); n];
        std::thread::scope(|s| {
            let jobs: Vec<_> = out
                .chunks_mut(per)
                .enumerate()
                .map(|(c, chunk)| {
                    s.spawn(move || {
                        chunk.iter_mut().enumerate().try_for_each(|(k, dst)| -> Result<()> {
                            let i = c * per + k;
                            let img = image::load_from_memory(&self.frames[i])?.to_rgb8();
                            let b = self.boxes[i];
                            *dst = imageops::crop_imm(&img, b[0], b[1], b[2] - b[0], b[3] - b[1]).to_image();
                            Ok(())
                        })
                    })
                })
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap())
        })?;
        Ok(out)
    }

    /// RGB stream frame of loop frame `i` (wraps). With alpha, the strip below the picture holds the mask at half size:
    /// its top half on the left, its bottom half on the right. Decoded once, on first use, and shared by every visitor
    /// (shortcut: ~12 MB per 2K frame, 1.5 GB for 124 frames; decode per frame instead if avatars get much longer).
    #[allow(dead_code)]
    pub fn canvas(&self, i: usize) -> &[u8] {
        &self.canvas.get_or_init(|| self.build_canvas().expect("avatar frames must decode"))[i % self.frames.len()]
    }

    #[allow(dead_code)]
    fn build_canvas(&self) -> Result<Vec<Vec<u8>>> {
        let n = self.frames.len();
        let per = n.div_ceil(std::thread::available_parallelism().map_or(4, |n| n.get()));
        let mut out = vec![Vec::new(); n];
        std::thread::scope(|s| {
            let jobs: Vec<_> = out
                .chunks_mut(per)
                .enumerate()
                .map(|(c, chunk)| s.spawn(move || chunk.iter_mut().enumerate().try_for_each(|(k, dst)| -> Result<()> { *dst = self.compose(c * per + k)?; Ok(()) })))
                .collect();
            jobs.into_iter().try_for_each(|j| j.join().unwrap())
        })?;
        Ok(out)
    }

    #[allow(dead_code)]
    fn compose(&self, i: usize) -> Result<Vec<u8>> {
        let (w, h) = self.pic_size();
        let img = image::load_from_memory(&self.frames[i])?.to_rgb8();
        let mut buf = imageops::crop_imm(&img, 0, 0, w, h).to_image().into_raw();
        if let Some(a) = self.alpha(i) {
            let a_full = image::load_from_memory(a)?.to_luma8();
            let a_crop = imageops::crop_imm(&a_full, 0, 0, w, h).to_image();
            let a = imageops::resize(&a_crop, w / 2, h / 2, imageops::FilterType::Triangle);
            let mut strip = vec![0u8; (w * (h / 4) * 3) as usize];
            let fade = (w / 2 * 3 / 100).max(1) as f32; // fade out at the side edges: a swaying figure cut off by the frame shows no hard line
            for (x, y, p) in a.enumerate_pixels() {
                let (row, col) = if y < h / 4 { (y, x) } else { (y - h / 4, x + w / 2) };
                let o = ((row * w + col) * 3) as usize;
                let edge = ((x.min(w / 2 - 1 - x) as f32 + 0.5) / fade).min(1.0);
                strip[o..o + 3].fill((p[0] as f32 * edge) as u8);
            }
            buf.extend_from_slice(&strip);
        }
        Ok(buf)
    }

    #[cfg(not(target_os = "ios"))]
    fn frame(&self, i: usize) -> Result<(RgbImage, [u32; 4])> {
        let (w, h) = self.pic_size();
        let pic = self.canvas(i)[..(w * h * 3) as usize].to_vec();
        Ok((RgbImage::from_raw(w, h, pic).context("canvas size")?, self.box_at(i)))
    }
}

/// Wav2Lip face input from an already-cropped face image, 6x96x96 CHW: masked face BGR + reference face BGR, /255.
#[cfg(not(target_os = "ios"))]
fn face_in_crop(crop: &RgbImage, dst: &mut [f32]) {
    let face = imageops::resize(crop, S as u32, S as u32, imageops::FilterType::Triangle);
    dst.fill(0.0);
    for (x, y, p) in face.enumerate_pixels() {
        for c in 0..3 {
            let v = p[2 - c] as f32 / 255.0; // RGB -> BGR
            let i = (y as usize) * S + x as usize;
            dst[(3 + c) * S * S + i] = v;
            if (y as usize) < S / 2 {
                dst[c * S * S + i] = v; // lower half stays zero (masked)
            }
        }
    }
}

#[cfg(not(target_os = "ios"))]
struct Sr {
    req: ov::InferRequest,
    _model: ov::CompiledModel,
    device: String,
    lo: Tensor,
}

#[cfg(not(target_os = "ios"))]
pub struct Engine {
    req: ov::InferRequest,
    _model: ov::CompiledModel,
    fixed: bool, // static batch: GPU is faster with it, NPU requires it
    audio: Tensor,
    face: Tensor,
    cached_batch: i64,
    sr: Option<Sr>, // optional 4x upscaler for the generated lower face
    device: String,
}

#[cfg(target_os = "ios")]
pub struct Engine(crate::metal_lipsync::MetalWav2Lip);

#[cfg(target_os = "ios")]
impl Engine {
    pub fn new(safetensors_path: &str, _device: &str, _sr: Option<(&str, &str)>, _cache_dir: Option<&str>) -> Result<Self> {
        Ok(Self(crate::metal_lipsync::MetalWav2Lip::new(safetensors_path)?))
    }

    #[allow(dead_code)]
    pub fn has_sr(&self) -> bool {
        false
    }

    pub fn device_name(&self) -> &'static str {
        self.0.device_name()
    }

    fn infer_crops(&mut self, faces: &[&RgbImage], mels: &[&[MelCol]]) -> Result<Vec<RgbImage>> {
        self.0.infer_crops(faces, mels)
    }
}

#[cfg(not(target_os = "ios"))]
const SR_TOP: usize = 40; // upscale rows 40..96 only: the blend below starts at 45% of the face
#[cfg(not(target_os = "ios"))]
const SR_X: usize = 4;

#[cfg(not(target_os = "ios"))]
impl Engine {
    /// `sr`: optional (esrgan_x4.xml, device); the upscaler is skipped with a warning if it can't be compiled.
    pub fn new(xml: &str, device: &str, sr: Option<(&str, &str)>, cache_dir: Option<&str>) -> Result<Self> {
        let core = ov::Core::new()?;
        let cache = cache_dir.filter(|s| !s.is_empty());
        core.configure(device, cache);
        let sr = sr.and_then(|(x, d)| {
            if d != device {
                core.configure(d, cache);
            }
            let r = (|| -> Result<_> {
                let m = core.read_model(x, &x.replace(".xml", ".bin"))?;
                let shape = [BATCH as i64, 3, (S - SR_TOP) as i64, S as i64];
                m.reshape_single_static(&shape)?;
                let c = core.compile_model(&m, d)?;
                let lo = Tensor::new(ElementType::F32, &Shape::new(&shape)?)?;
                Ok(Sr { req: c.create_infer_request()?, _model: c, device: d.to_string(), lo })
            })();
            r.map_err(|e| crate::log!("upscaler {x} on {d} disabled: {e}")).ok()
        });
        let fixed = device != "CPU"; // CPU keeps the dynamic batch so short streaming batches cost less
        let b = BATCH as i64;
        let compiled = if fixed {
            let model = core.read_model(xml, &xml.replace(".xml", ".bin"))?;
            model.reshape_named_static(&[(c"audio", &[b, 1, 80, 16]), (c"face", &[b, 6, S as i64, S as i64])])?;
            core.compile_model(&model, device)?
        } else {
            core.compile_model_from_file(xml, device)?
        };
        let audio = Tensor::new(ElementType::F32, &Shape::new(&[b, 1, 80, 16])?)?;
        let face = Tensor::new(ElementType::F32, &Shape::new(&[b, 6, S as i64, S as i64])?)?;
        Ok(Self { req: compiled.create_infer_request()?, _model: compiled, fixed, audio, face, cached_batch: b, sr, device: device.into() })
    }

    pub fn has_sr(&self) -> bool {
        self.sr.is_some()
    }

    /// Run Wav2Lip on up to BATCH pre-cropped face images and mel windows, returning generated faces as RGB images
    /// (96x96, or 384x384 with only the upscaled lower part filled when the upscaler is on).
    fn infer_crops(&mut self, faces: &[&RgbImage], mels: &[&[MelCol]]) -> Result<Vec<RgbImage>> {
        let b = if self.fixed { BATCH } else { mels.len() } as i64; // padded rows are discarded below
        if self.cached_batch != b {
            self.audio = Tensor::new(ElementType::F32, &Shape::new(&[b, 1, 80, 16])?)?;
            self.face = Tensor::new(ElementType::F32, &Shape::new(&[b, 6, S as i64, S as i64])?)?;
            self.cached_batch = b;
        }
        let a = self.audio.get_data_mut::<f32>()?;
        for (n, win) in mels.iter().enumerate() {
            for (t, col) in win.iter().enumerate() {
                for m in 0..80 {
                    a[n * 80 * 16 + m * 16 + t] = col[m];
                }
            }
        }
        if mels.len() < b as usize {
            a[mels.len() * 80 * 16..].fill(0.0);
        }
        let fdata = self.face.get_data_mut::<f32>()?;
        for (chunk, img) in fdata.chunks_mut(6 * S * S).zip(faces) {
            face_in_crop(img, chunk);
        }
        if faces.len() < b as usize {
            fdata[faces.len() * 6 * S * S..].fill(0.0);
        }
        self.req.set_tensor(c"audio", &self.audio)?;
        self.req.set_tensor(c"face", &self.face)?;
        let t = std::time::Instant::now();
        self.req.infer()?;
        crate::telemetry::busy(&self.device, "wav2lip", t.elapsed());
        let out = self.req.get_tensor(c"out")?;
        let mouths = out.as_f32()?; // [b, 3, 96, 96] BGR 0..1
        let px = |v: f32| (v * 255.0).clamp(0.0, 255.0) as u8;
        let Some(sr) = &mut self.sr else {
            return Ok(mouths
                .chunks(3 * S * S)
                .take(mels.len())
                .map(|m| {
                    RgbImage::from_fn(S as u32, S as u32, |x, y| {
                        let i = y as usize * S + x as usize;
                        image::Rgb([px(m[2 * S * S + i]), px(m[S * S + i]), px(m[i])])
                    })
                })
                .collect());
        };
        let (h, hs, ws) = (S - SR_TOP, (S - SR_TOP) * SR_X, S * SR_X);
        let lo_data = sr.lo.get_data_mut::<f32>()?;
        for (dst, m) in lo_data.chunks_mut(3 * h * S).zip(mouths.chunks(3 * S * S)) {
            for c in 0..3 {
                let src = &m[(2 - c) * S * S + SR_TOP * S..(3 - c) * S * S]; // BGR -> RGB, lower rows
                dst[c * h * S..(c + 1) * h * S].copy_from_slice(src);
            }
        }
        if (b as usize) < BATCH {
            lo_data[b as usize * 3 * h * S..].fill(0.0);
        }
        sr.req.set_input_tensor(&sr.lo)?;
        let t = std::time::Instant::now();
        sr.req.infer()?;
        crate::telemetry::busy(&sr.device, "upscaler", t.elapsed());
        let up = sr.req.get_output_tensor_by_index(0)?;
        Ok(up
            .as_f32()?
            .chunks(3 * hs * ws)
            .take(mels.len())
            .map(|u| {
                RgbImage::from_fn(ws as u32, ws as u32, |x, y| {
                    let y = y as usize;
                    if y < SR_TOP * SR_X {
                        return image::Rgb([0, 0, 0]); // never blended
                    }
                    let i = (y - SR_TOP * SR_X) * ws + x as usize;
                    image::Rgb([px(u[i]), px(u[hs * ws + i]), px(u[2 * hs * ws + i])])
                })
            })
            .collect())
    }
}

impl Engine {
    /// Blend the generated lower face onto the cropped face box with an elliptical mouth/chin mask
    /// (preserving native 2K cheeks & side hair) and gentle per-frame seam color harmonization.
    fn composite_crop(face: &RgbImage, mouth: &RgbImage) -> RgbImage {
        let (w, h) = face.dimensions();
        let mut out = face.clone();
        if w == 0 || h == 0 {
            return out;
        }
        let big = imageops::resize(mouth, w, h, imageops::FilterType::Triangle);
        let smoothstep = |edge0: f32, edge1: f32, x: f32| -> f32 {
            let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };

        // Measure color-cast drift on the unmasked upper-seam band (fy 0.43..0.50, fx 0.25..0.75)
        // where Wav2Lip+ESRGAN reproduces the original nose/cheek skin; apply a gentle clamped offset
        // so the generated lower face matches each frame's exact skin tone without touching lip saturation.
        let (src, dst): (&[u8], &mut [u8]) = (big.as_raw(), out.as_mut());
        let stride = w as usize * 3;
        let mut delta = [0.0f32; 3];
        {
            let y0 = ((h as f32 * 0.43) as usize).min(h as usize);
            let y1 = ((h as f32 * 0.50) as usize).min(h as usize);
            let x0 = ((w as f32 * 0.25) as usize).min(w as usize);
            let x1 = ((w as f32 * 0.75) as usize).min(w as usize);
            let (mut sum_f, mut sum_m, mut cnt) = ([0.0f64; 3], [0.0f64; 3], 0u64);
            for y in y0..y1 {
                let row_s = &src[y * stride..(y + 1) * stride];
                let row_d = &dst[y * stride..(y + 1) * stride];
                for x in x0..x1 {
                    let o = x * 3;
                    for c in 0..3 {
                        sum_f[c] += row_d[o + c] as f64;
                        sum_m[c] += row_s[o + c] as f64;
                    }
                    cnt += 1;
                }
            }
            if cnt > 0 {
                let n = cnt as f64;
                let diff = [
                    (sum_f[0] - sum_m[0]) / n,
                    (sum_f[1] - sum_m[1]) / n,
                    (sum_f[2] - sum_m[2]) / n,
                ];
                // Only harmonize realistic skin/lighting drift (< 48 luma units); ignore unrelated synthetic fixtures.
                let mag = (diff[0].abs() + diff[1].abs() + diff[2].abs()) / 3.0;
                if mag < 48.0 {
                    for c in 0..3 {
                        delta[c] = (diff[c] as f32).clamp(-18.0, 18.0);
                    }
                }
            }
        }

        let wf = w as f32;
        let hf = h as f32;
        for y in 0..h as usize {
            let fy = y as f32 / hf;
            if fy <= 0.45 {
                continue;
            }
            let wy = smoothstep(0.45, 0.57, fy) * smoothstep(1.0, 0.90, fy);
            if wy <= 0.0 {
                continue;
            }
            let dy = (fy - 0.72) / 0.27;
            let row_s = &src[y * stride..(y + 1) * stride];
            let row_d = &mut dst[y * stride..(y + 1) * stride];
            for x in 0..w as usize {
                let fx = x as f32 / wf;
                let dx = (fx - 0.50) / 0.42;
                let d = (dx * dx + dy * dy).sqrt();
                let w_ell = smoothstep(1.0, 0.64, d);
                let a = wy * w_ell;
                if a > 0.0 {
                    let o = x * 3;
                    let inv = 1.0 - a;
                    for c in 0..3 {
                        let sc = (row_s[o + c] as f32 + delta[c]).clamp(0.0, 255.0);
                        row_d[o + c] = (sc * a + row_d[o + c] as f32 * inv).round() as u8;
                    }
                }
            }
        }
        out
    }
}

/// Turns a growing mel stream into video frames, Wav2Lip-style (25 fps, 16-col windows).
pub struct Lipsync {
    pub mel: MelStream,
    next_frame: usize,
    start: usize, // avatar loop frame shown with video frame 0
}

impl Lipsync {
    pub fn new(start: usize) -> Self {
        Self { mel: MelStream::new(), next_frame: 0, start }
    }

    /// Render lip-sync face patches for every frame whose mel window is available. With `last`, also flush the tail.
    pub fn drain_patches(&mut self, eng: &mut Engine, av: &Avatar, last: bool) -> Result<Vec<(usize, crate::stream::Patch)>> {
        if last {
            self.mel.finish();
            // Pad trailing silence mel (-4.0 floor) so the final ~4 frames (160 ms) smoothly close
            // to silence instead of stopping short and triggering late/un-synced tail frames.
            let orig_cols = self.mel.cols.len();
            if orig_cols >= 2 {
                let target_frames = (orig_cols * FPS).div_ceil(80);
                let need_cols = frame_start(target_frames.saturating_sub(1), FPS) + 16;
                if self.mel.cols.len() < need_cols {
                    self.mel.cols.resize(need_cols, [-4.0; 80]);
                }
            }
        }
        let cols = &self.mel.cols;
        let mut wins = Vec::new();
        loop {
            let st = frame_start(self.next_frame + wins.len(), FPS);
            if st + 16 <= cols.len() {
                wins.push(&cols[st..st + 16]);
            } else {
                break;
            }
        }
        if !last {
            wins.truncate(wins.len() / BATCH * BATCH); // full batches only: fixed-shape GPU/NPU runs cost the same at 2 or 8
        }
        let mut out = Vec::with_capacity(wins.len());
        for batch in wins.chunks(BATCH) {
            let faces: Vec<&RgbImage> = (0..batch.len()).map(|k| av.face_crop(self.start + self.next_frame + k)).collect();
            let boxes: Vec<[u32; 4]> = (0..batch.len()).map(|k| av.box_at(self.start + self.next_frame + k)).collect();
            let mouths = eng.infer_crops(&faces, batch)?;
            let imgs: Vec<RgbImage> = std::thread::scope(|s| {
                let jobs: Vec<_> = mouths.iter().zip(&faces).map(|(mouth, &face)| s.spawn(move || Engine::composite_crop(face, mouth))).collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect()
            });
            for (img, b) in imgs.into_iter().zip(boxes) {
                out.push((self.next_frame, crate::stream::Patch { x: b[0], y: b[1], img }));
                self.next_frame += 1;
            }
        }
        Ok(out)
    }

    /// Render every frame whose mel window is available (full frames, for the offline `render` CLI).
    #[cfg(not(target_os = "ios"))]
    pub fn drain(&mut self, eng: &mut Engine, av: &Avatar, last: bool) -> Result<Vec<(usize, RgbImage)>> {
        let start = self.start;
        self.drain_patches(eng, av, last)?
            .into_iter()
            .map(|(idx, p)| {
                let (mut frame, _) = av.frame(start + idx)?;
                let (w, h) = frame.dimensions();
                let pw = p.img.width().min(w.saturating_sub(p.x)) as usize * 3;
                let (src, dst): (&[u8], &mut [u8]) = (p.img.as_raw(), frame.as_mut());
                let (s_stride, d_stride) = (p.img.width() as usize * 3, w as usize * 3);
                for r in 0..p.img.height().min(h.saturating_sub(p.y)) as usize {
                    let o = (p.y as usize + r) * d_stride + p.x as usize * 3;
                    dst[o..o + pw].copy_from_slice(&src[r * s_stride..r * s_stride + pw]);
                }
                Ok((idx, frame))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn composite_crop_preserves_top_and_feathers_lower_face() {
        let base = image::Rgb([20, 40, 60]);
        let fg = image::Rgb([220, 200, 180]);
        let face = RgbImage::from_pixel(200, 240, base);
        let mouth = RgbImage::from_pixel(96, 96, fg);
        let out = Engine::composite_crop(&face, &mouth);
        assert_eq!(out.dimensions(), (200, 240));

        // Top 45% (fy <= 0.45 => y <= 108) must be strictly untouched
        for y in 0..=108 {
            for x in 0..200 {
                assert_eq!(*out.get_pixel(x, y), base, "top face modified at ({x}, {y})");
            }
        }
        // Left edge (fx = 0) stays untouched
        for y in 0..240 {
            assert_eq!(*out.get_pixel(0, y), base, "left seam modified at y={y}");
        }
        // Lower center (fx = 0.5, fy = 0.72 => d = 0, a = 1.0) takes the generated mouth completely
        assert_eq!(*out.get_pixel(100, 173), fg);
        // Far lower-side corner outside ellipse (fx = 0.05, fy = 0.85) stays native 2K base
        assert_eq!(*out.get_pixel(10, 204), base);
        // Feather transition on upper lip seam (fx = 0.5, fy = 0.51 => smoothstep(0.45,0.57,0.51)=0.5)
        let mid = out.get_pixel(100, 122).0;
        assert!(mid[0] > 60 && mid[0] < 180, "expected feathered blend, got {}", mid[0]);

        // Seam color harmonization: mild +10 RGB cast on mouth is corrected toward original skin tone
        let skin = image::Rgb([180, 150, 140]);
        let shifted = image::Rgb([190, 160, 150]);
        let harm = Engine::composite_crop(&RgbImage::from_pixel(200, 240, skin), &RgbImage::from_pixel(96, 96, shifted));
        assert_eq!(*harm.get_pixel(100, 173), skin);
        // Degenerate zero-sized crop does not panic
        assert_eq!(Engine::composite_crop(&RgbImage::new(0, 0), &mouth).dimensions(), (0, 0));
    }

    #[test]
    fn canvas_size_is_always_even_for_h264_with_and_without_alpha() {
        for &(w, h) in &[(1188, 1316), (1189, 1317), (1080, 1456), (640, 484)] {
            for with_alpha in [false, true] {
                let av = Avatar {
                    frames: vec![vec![]],
                    alphas: if with_alpha { vec![vec![]] } else { vec![] },
                    boxes: vec![[0, 0, 10, 10]],
                    size: (w, h),
                    faces: std::sync::OnceLock::new(),
                    canvas: std::sync::OnceLock::new(),
                };
                let (pw, ph) = av.pic_size();
                let (cw, ch) = av.canvas_size();
                assert_eq!(cw % 2, 0, "odd canvas width {cw} for ({w},{h}) alpha={with_alpha}");
                assert_eq!(ch % 2, 0, "odd canvas height {ch} for ({w},{h}) alpha={with_alpha}");
                if with_alpha {
                    assert_eq!(ph % 8, 0);
                    assert_eq!(ch, ph + ph / 4);
                } else {
                    assert_eq!((cw, ch), (pw, ph));
                }
            }
        }
        // Verify real default avatar canvas encodes through OpenH264 YUVBuffer without panicking
        #[cfg(not(target_os = "ios"))]
        if std::path::Path::new("assets/fox9.json").is_file() {
            let av = Avatar::load("assets/fox9.json").unwrap();
            let (cw, ch) = av.canvas_size();
            assert_eq!(cw % 2, 0);
            assert_eq!(ch % 2, 0);
            let mut yuv = openh264::formats::YUVBuffer::new(cw as usize, ch as usize);
            yuv.read_rgb8(openh264::formats::RgbSliceU8::new(av.canvas(0), (cw as usize, ch as usize)));
            let mut enc = openh264::encoder::Encoder::new().unwrap();
            let bs = enc.encode(&yuv).unwrap().to_vec();
            assert!(!bs.is_empty(), "OpenH264 produced empty bitstream for {cw}x{ch}");
        }
    }
}
