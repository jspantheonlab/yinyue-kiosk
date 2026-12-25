//! Wav2Lip on OpenVINO: avatar image or loop clip + streaming mel -> composited RGB frames.
use crate::mel::{frame_start, MelCol, MelStream};
use crate::ov;
use anyhow::{Context, Result};
use image::{imageops, GenericImageView, RgbImage};
use openvino::{ElementType, Shape, Tensor};

pub const FPS: usize = 25;
const S: usize = 96;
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
    /// `json_path` from tools/prep_avatar.py ({"image", "box"}) or tools/prep_video.py ({"frames": "dir/%04d.jpg", "alpha"?, "count", "boxes"}).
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

    /// Picture size as streamed: even width, height a multiple of 4 (the mask strip is a quarter of it).
    pub fn pic_size(&self) -> (u32, u32) {
        (self.size.0 & !1, self.size.1 & !3)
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
    pub fn canvas(&self, i: usize) -> &[u8] {
        &self.canvas.get_or_init(|| self.build_canvas().expect("avatar frames must decode"))[i % self.frames.len()]
    }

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

    fn compose(&self, i: usize) -> Result<Vec<u8>> {
        let (w, h) = self.pic_size();
        let img = image::load_from_memory(&self.frames[i])?.to_rgb8();
        let mut buf = imageops::crop_imm(&img, 0, 0, w, h).to_image().into_raw();
        if let Some(a) = self.alpha(i) {
            let a = imageops::resize(&image::load_from_memory(a)?.to_luma8(), w / 2, h / 2, imageops::FilterType::Triangle);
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

    fn frame(&self, i: usize) -> Result<(RgbImage, [u32; 4])> {
        let (w, h) = self.pic_size();
        let pic = self.canvas(i)[..(w * h * 3) as usize].to_vec();
        Ok((RgbImage::from_raw(w, h, pic).context("canvas size")?, self.box_at(i)))
    }
}

/// Wav2Lip face input from an already-cropped face image, 6x96x96 CHW: masked face BGR + reference face BGR, /255.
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

struct Sr {
    req: ov::InferRequest,
    _model: ov::CompiledModel,
    device: String,
    lo: Tensor,
}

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

const SR_TOP: usize = 40; // upscale rows 40..96 only: the blend below starts at 45% of the face
const SR_X: usize = 4;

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

    /// Blend the generated lower face onto the cropped face box, feathering top/sides/bottom to hide seams.
    fn composite_crop(face: &RgbImage, mouth: &RgbImage) -> RgbImage {
        let (w, h) = face.dimensions();
        let mut out = face.clone();
        if w == 0 || h == 0 {
            return out;
        }
        let big = imageops::resize(mouth, w, h, imageops::FilterType::Triangle);
        let ramp = |d: f32, len: f32| (d / len).clamp(0.0, 1.0);
        let ax: Vec<f32> = (0..w)
            .map(|x| {
                let fx = x as f32 / w as f32;
                ramp(fx, 0.12) * ramp(1.0 - fx, 0.12)
            })
            .collect();
        let ay: Vec<f32> = (0..h)
            .map(|y| {
                let fy = y as f32 / h as f32;
                ramp(fy - 0.45, 0.15) * ramp(1.0 - fy, 0.12)
            })
            .collect();
        let (src, dst): (&[u8], &mut [u8]) = (big.as_raw(), out.as_mut());
        let stride = w as usize * 3;
        for (y, &wy) in ay.iter().enumerate() {
            if wy == 0.0 {
                continue;
            }
            let row_s = &src[y * stride..(y + 1) * stride];
            let row_d = &mut dst[y * stride..(y + 1) * stride];
            for (x, &wx) in ax.iter().enumerate() {
                let a = wy * wx;
                if a > 0.0 {
                    let o = x * 3;
                    let inv = 1.0 - a;
                    for c in 0..3 {
                        row_d[o + c] = (row_s[o + c] as f32 * a + row_d[o + c] as f32 * inv) as u8;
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
        }
        let cols = &self.mel.cols;
        let mut wins = Vec::new();
        loop {
            let st = frame_start(self.next_frame + wins.len(), FPS);
            if st + 16 <= cols.len() {
                wins.push(&cols[st..st + 16]);
            } else {
                // Wav2Lip appends one final window aligned to the end, then stops
                if last && cols.len() >= 16 {
                    wins.push(&cols[cols.len() - 16..]);
                }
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
        // Lower center (fx = 0.5, fy = 0.75 => a = 1.0) takes the generated mouth completely
        assert_eq!(*out.get_pixel(100, 180), fg);
        // Feather transition at fy = 0.525 (y = 126, a = 0.5) is midway between base and fg
        let mid = out.get_pixel(100, 126).0;
        assert!((mid[0] as i32 - 120).abs() <= 1, "expected ~120, got {}", mid[0]);
        assert!((mid[1] as i32 - 120).abs() <= 1, "expected ~120, got {}", mid[1]);
        assert!((mid[2] as i32 - 120).abs() <= 1, "expected ~120, got {}", mid[2]);
        // Degenerate zero-sized crop does not panic
        assert_eq!(Engine::composite_crop(&RgbImage::new(0, 0), &mouth).dimensions(), (0, 0));
    }
}
