//! Wav2Lip on OpenVINO: avatar image or loop clip + streaming mel -> composited RGB frames.
use crate::mel::{frame_start, MelCol, MelStream};
use anyhow::{Context, Result};
use image::{imageops, GenericImageView, RgbImage};
use openvino::{Core, DeviceType, ElementType, InferRequest, PartialShape, Shape, Tensor};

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
        Ok(Self { frames, alphas, boxes: boxes.iter().map(|b| [b[0], b[1], b[2], b[3]]).collect(), size, canvas: Default::default() })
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

/// Wav2Lip face input, 6x96x96 CHW: masked face BGR + reference face BGR, /255.
fn face_in(img: &RgbImage, b: [u32; 4], dst: &mut [f32]) {
    let crop = imageops::crop_imm(img, b[0], b[1], b[2] - b[0], b[3] - b[1]).to_image();
    let face = imageops::resize(&crop, S as u32, S as u32, imageops::FilterType::Triangle);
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

pub struct Engine {
    req: InferRequest,
    _model: openvino::CompiledModel,
    fixed: bool, // static batch: GPU is faster with it, NPU requires it
    sr: Option<(InferRequest, openvino::CompiledModel, String)>, // optional 4x upscaler for the generated lower face, and its device
    device: String,
}

const SR_TOP: usize = 40; // upscale rows 40..96 only: the blend below starts at 45% of the face
const SR_X: usize = 4;

impl Engine {
    /// `sr`: optional (esrgan_x4.xml, device); the upscaler is skipped with a warning if it can't be compiled.
    pub fn new(xml: &str, device: &str, sr: Option<(&str, &str)>) -> Result<Self> {
        let mut core = Core::new()?;
        let sr = sr.and_then(|(x, d)| {
            let r = (|| -> Result<_> {
                let mut m = core.read_model_from_file(x, &x.replace(".xml", ".bin"))?;
                m.reshape_single_input(&PartialShape::new_static(4, &[BATCH as i64, 3, (S - SR_TOP) as i64, S as i64])?)?;
                let c = core.compile_model(&m, DeviceType::from(d))?;
                Ok((c.create_infer_request()?, c, d.to_string()))
            })();
            r.map_err(|e| crate::log!("upscaler {x} on {d} disabled: {e}")).ok()
        });
        let mut model = core.read_model_from_file(xml, &xml.replace(".xml", ".bin"))?;
        let fixed = device != "CPU"; // CPU keeps the dynamic batch so short streaming batches cost less
        if fixed {
            let b = BATCH as i64;
            model.reshape(&[
                ("audio", &PartialShape::new_static(4, &[b, 1, 80, 16])?),
                ("face", &PartialShape::new_static(4, &[b, 6, S as i64, S as i64])?),
            ])?;
        }
        let compiled = core.compile_model(&model, DeviceType::from(device))?;
        Ok(Self { req: compiled.create_infer_request()?, _model: compiled, fixed, sr, device: device.into() })
    }

    pub fn has_sr(&self) -> bool {
        self.sr.is_some()
    }

    /// Run Wav2Lip on up to BATCH mel windows, returning the generated faces as RGB images
    /// (96x96, or 384x384 with only the upscaled lower part filled when the upscaler is on).
    fn infer(&mut self, faces: &[(RgbImage, [u32; 4])], mels: &[&[MelCol]]) -> Result<Vec<RgbImage>> {
        let b = if self.fixed { BATCH } else { mels.len() } as i64; // padded rows are discarded below
        let mut audio = Tensor::new(ElementType::F32, &Shape::new(&[b, 1, 80, 16])?)?;
        let a = audio.get_data_mut::<f32>()?;
        for (n, win) in mels.iter().enumerate() {
            for (t, col) in win.iter().enumerate() {
                for m in 0..80 {
                    a[n * 80 * 16 + m * 16 + t] = col[m];
                }
            }
        }
        let mut face = Tensor::new(ElementType::F32, &Shape::new(&[b, 6, S as i64, S as i64])?)?;
        for (chunk, (img, b)) in face.get_data_mut::<f32>()?.chunks_mut(6 * S * S).zip(faces) {
            face_in(img, *b, chunk);
        }
        self.req.set_tensor("audio", &audio)?;
        self.req.set_tensor("face", &face)?;
        let t = std::time::Instant::now();
        self.req.infer()?;
        crate::telemetry::busy(&self.device, "wav2lip", t.elapsed());
        let out = self.req.get_tensor("out")?;
        let mouths = out.get_data::<f32>()?; // [b, 3, 96, 96] BGR 0..1
        let px = |v: f32| (v * 255.0).clamp(0.0, 255.0) as u8;
        let Some((sr, _, sr_dev)) = &mut self.sr else {
            return Ok(mouths.chunks(3 * S * S).take(mels.len()).map(|m| {
                RgbImage::from_fn(S as u32, S as u32, |x, y| {
                    let i = y as usize * S + x as usize;
                    image::Rgb([px(m[2 * S * S + i]), px(m[S * S + i]), px(m[i])])
                })
            }).collect());
        };
        let (h, hs, ws) = (S - SR_TOP, (S - SR_TOP) * SR_X, S * SR_X);
        let mut lo = Tensor::new(ElementType::F32, &Shape::new(&[BATCH as i64, 3, h as i64, S as i64])?)?;
        for (dst, m) in lo.get_data_mut::<f32>()?.chunks_mut(3 * h * S).zip(mouths.chunks(3 * S * S)) {
            for c in 0..3 {
                let src = &m[(2 - c) * S * S + SR_TOP * S..(3 - c) * S * S]; // BGR -> RGB, lower rows
                dst[c * h * S..(c + 1) * h * S].copy_from_slice(src);
            }
        }
        sr.set_input_tensor(&lo)?;
        let t = std::time::Instant::now();
        sr.infer()?;
        crate::telemetry::busy(sr_dev, "upscaler", t.elapsed());
        let up = sr.get_output_tensor_by_index(0)?;
        Ok(up.get_data::<f32>()?.chunks(3 * hs * ws).take(mels.len()).map(|u| {
            RgbImage::from_fn(ws as u32, ws as u32, |x, y| {
                let y = y as usize;
                if y < SR_TOP * SR_X { return image::Rgb([0, 0, 0]); } // never blended
                let i = (y - SR_TOP * SR_X) * ws + x as usize;
                image::Rgb([px(u[i]), px(u[hs * ws + i]), px(u[2 * hs * ws + i])])
            })
        }).collect())
    }

    fn composite(mut frame: RgbImage, box_: [u32; 4], small: &RgbImage) -> RgbImage {
        let [x1, y1, x2, y2] = box_;
        let big = imageops::resize(small, x2 - x1, y2 - y1, imageops::FilterType::Triangle);
        let (w, h) = big.dimensions();
        let ramp = |d: f32, len: f32| (d / len).clamp(0.0, 1.0);
        for (x, y, p) in big.enumerate_pixels() {
            // only the lower face changes: fade in below the nose, feather sides/bottom to hide the box seam
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let a = ramp(fy - 0.45, 0.15) * ramp(fx, 0.12) * ramp(1.0 - fx, 0.12) * ramp(1.0 - fy, 0.12);
            if a > 0.0 {
                let o = frame.get_pixel_mut(x1 + x, y1 + y);
                for c in 0..3 {
                    o[c] = (p[c] as f32 * a + o[c] as f32 * (1.0 - a)) as u8;
                }
            }
        }
        frame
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

    /// Render every frame whose mel window is available. With `last`, also flush the tail.
    pub fn drain(&mut self, eng: &mut Engine, av: &Avatar, last: bool) -> Result<Vec<(usize, RgbImage)>> {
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
            let faces = (0..batch.len()).map(|k| av.frame(self.start + self.next_frame + k)).collect::<Result<Vec<_>>>()?;
            let mouths = eng.infer(&faces, batch)?;
            // one thread per frame: blending into a 2K frame takes ~30 ms, too slow for 25 fps on one core
            let frames: Vec<_> = std::thread::scope(|s| {
                let jobs: Vec<_> = mouths.into_iter().zip(faces).map(|(mouth, (img, b))| s.spawn(move || Engine::composite(img, b, &mouth))).collect();
                jobs.into_iter().map(|j| j.join().unwrap()).collect()
            });
            for f in frames {
                out.push((self.next_frame, f));
                self.next_frame += 1;
            }
        }
        Ok(out)
    }
}
