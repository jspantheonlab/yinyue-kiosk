//! Minimal safe wrappers over the OpenVINO GenAI C API: LLM/VLM chat, Whisper ASR, Kokoro or Qwen3-TTS (voice clone) TTS.
use anyhow::{bail, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::null_mut;

type Status = i32;
#[repr(C)]
struct Streamer {
    cb: extern "C" fn(*const c_char, *mut c_void) -> i32,
    args: *mut c_void,
}

#[link(name = "openvino_genai_c")]
#[link(name = "openvino_c")]
unsafe extern "C" {
    fn ov_genai_llm_pipeline_create(path: *const c_char, dev: *const c_char, n: usize, out: *mut *mut c_void, ...) -> Status;
    fn ov_genai_llm_pipeline_free(p: *mut c_void);
    fn ov_genai_llm_pipeline_get_generation_config(p: *const c_void, c: *mut *mut c_void) -> Status;
    fn ov_genai_generation_config_set_max_new_tokens(c: *mut c_void, v: usize) -> Status;
    fn ov_genai_generation_config_set_temperature(c: *mut c_void, v: f32) -> Status;
    fn ov_genai_generation_config_set_top_p(c: *mut c_void, v: f32) -> Status;
    fn ov_genai_generation_config_set_top_k(c: *mut c_void, v: usize) -> Status;
    fn ov_genai_generation_config_free(c: *mut c_void);
    fn ov_genai_llm_pipeline_generate_with_history(p: *mut c_void, h: *const c_void, c: *const c_void, s: *const Streamer, r: *mut *mut c_void) -> Status;
    fn ov_genai_decoded_results_free(r: *mut c_void);
    fn ov_genai_vlm_pipeline_create(path: *const c_char, dev: *const c_char, n: usize, out: *mut *mut c_void, ...) -> Status;
    fn ov_genai_vlm_pipeline_free(p: *mut c_void);
    fn ov_genai_vlm_pipeline_get_generation_config(p: *const c_void, c: *mut *mut c_void) -> Status;
    fn ov_genai_vlm_pipeline_generate_with_history(p: *mut c_void, h: *const c_void, rgbs: *const *const c_void, n: usize, c: *const c_void, s: *const Streamer, r: *mut *mut c_void) -> Status;
    fn ov_genai_vlm_decoded_results_free(r: *mut c_void);
    fn ov_genai_json_container_create_from_json_string(c: *mut *mut c_void, s: *const c_char) -> i32;
    fn ov_genai_json_container_free(c: *mut c_void);
    fn ov_genai_chat_history_create_from_json_container(h: *mut *mut c_void, m: *const c_void) -> i32;
    fn ov_genai_chat_history_set_extra_context(h: *mut c_void, c: *const c_void) -> i32;
    fn ov_genai_chat_history_free(h: *mut c_void);

    fn ov_genai_whisper_pipeline_create(path: *const c_char, dev: *const c_char, n: usize, out: *mut *mut c_void, ...) -> Status;
    fn ov_genai_whisper_pipeline_free(p: *mut c_void);
    fn ov_genai_whisper_pipeline_generate(p: *mut c_void, pcm: *const f32, n: usize, c: *const c_void, r: *mut *mut c_void) -> Status;
    fn ov_genai_whisper_decoded_results_get_string(r: *const c_void, out: *mut c_char, n: *mut usize) -> Status;
    fn ov_genai_whisper_decoded_results_free(r: *mut c_void);

    fn ov_genai_text2speech_pipeline_create(path: *const c_char, dev: *const c_char, n: usize, out: *mut *mut c_void, ...) -> Status;
    fn ov_genai_text2speech_pipeline_free(p: *mut c_void);
    fn ov_genai_text2speech_pipeline_generate(p: *mut c_void, text: *const c_char, emb: *const c_void, c: *const c_void, r: *mut *mut c_void) -> Status;
    fn ov_genai_text2speech_decoded_results_get_speech_at(r: *const c_void, i: usize, t: *mut *mut c_void) -> Status;
    fn ov_genai_text2speech_decoded_results_get_output_sample_rate(r: *const c_void, sr: *mut u32) -> Status;
    fn ov_genai_text2speech_decoded_results_free(r: *mut c_void);
    fn ov_genai_text2speech_decoded_results_get_speaker_embedding(r: *const c_void, t: *mut *mut c_void) -> Status;
    fn ov_genai_text2speech_decoded_results_get_ref_codec_ids(r: *const c_void, t: *mut *mut c_void) -> Status;
    fn ov_genai_text2speech_pipeline_get_generation_config(p: *const c_void, c: *mut *mut c_void) -> Status;
    fn ov_genai_speech_generation_config_free(c: *mut c_void);
    fn ov_genai_speech_generation_config_set_language(c: *mut c_void, l: *const c_char) -> Status;
    fn ov_genai_speech_generation_config_set_ref_text(c: *mut c_void, t: *const c_char) -> Status;
    fn ov_genai_speech_generation_config_set_ref_audio(c: *mut c_void, t: *const c_void) -> Status;
    fn ov_genai_speech_generation_config_set_ref_codec_ids(c: *mut c_void, t: *const c_void) -> Status;
    fn ov_genai_speech_generation_config_get_generation_config(c: *const c_void, g: *mut *mut c_void) -> Status;
    fn ov_genai_speech_generation_config_set_generation_config(c: *mut c_void, g: *const c_void) -> Status;
    fn ov_genai_speech_generation_config_set_subtalker_temperature(c: *mut c_void, v: f32) -> Status;
    fn ov_genai_speech_generation_config_set_subtalker_top_p(c: *mut c_void, v: f32) -> Status;
    fn ov_genai_speech_generation_config_set_subtalker_top_k(c: *mut c_void, v: u32) -> Status;

    fn ov_tensor_data(t: *const c_void, data: *mut *mut c_void) -> Status;
    fn ov_tensor_get_size(t: *const c_void, n: *mut usize) -> Status;
    fn ov_tensor_free(t: *mut c_void);
}

fn ck(s: Status, what: &str) -> Result<()> {
    if s != 0 {
        bail!("{what} failed (ov_status {s})");
    }
    Ok(())
}

type CreateFn = unsafe extern "C" fn(*const c_char, *const c_char, usize, *mut *mut c_void, ...) -> Status;

fn create_pipeline(create: CreateFn, what: &str, dir: &str, device: &str, cache_dir: Option<&str>) -> Result<*mut c_void> {
    let (d, dev) = (CString::new(dir)?, CString::new(device)?);
    let cache = cache_dir.filter(|s| !s.is_empty());
    if let Some(c) = cache {
        let _ = std::fs::create_dir_all(c);
    }
    let cache_c = cache.map(CString::new).transpose()?;
    let hint = crate::env("OV_HINT", "LATENCY");
    let hint_c = (!hint.is_empty()).then(|| CString::new(hint)).transpose()?;
    let (k_cache, k_hint) = (c"CACHE_DIR", c"PERFORMANCE_HINT");
    let mut p = null_mut();
    if let (Some(c), Some(h)) = (&cache_c, &hint_c) {
        let s = unsafe { create(d.as_ptr(), dev.as_ptr(), 4, &mut p, k_cache.as_ptr(), c.as_ptr(), k_hint.as_ptr(), h.as_ptr()) };
        if s == 0 {
            return Ok(p);
        }
        crate::log!("{what} ({device}) with CACHE_DIR + PERFORMANCE_HINT failed (ov_status {s}), retrying");
        p = null_mut();
    }
    if let Some(c) = &cache_c {
        let s = unsafe { create(d.as_ptr(), dev.as_ptr(), 2, &mut p, k_cache.as_ptr(), c.as_ptr()) };
        if s == 0 {
            return Ok(p);
        }
        crate::log!("{what} ({device}) with CACHE_DIR failed (ov_status {s}), retrying without properties");
        p = null_mut();
    } else if let Some(h) = &hint_c {
        let s = unsafe { create(d.as_ptr(), dev.as_ptr(), 2, &mut p, k_hint.as_ptr(), h.as_ptr()) };
        if s == 0 {
            return Ok(p);
        }
        crate::log!("{what} ({device}) with PERFORMANCE_HINT failed (ov_status {s}), retrying without properties");
        p = null_mut();
    }
    ck(unsafe { create(d.as_ptr(), dev.as_ptr(), 0, &mut p) }, what)?;
    Ok(p)
}

macro_rules! pipeline {
    ($name:ident, $create:ident, $free:ident) => {
        pub struct $name(*mut c_void);
        unsafe impl Send for $name {} // used from one thread at a time behind a Mutex
        impl $name {
            pub fn new(dir: &str, device: &str, cache_dir: Option<&str>) -> Result<Self> {
                Ok(Self(create_pipeline($create, stringify!($create), dir, device, cache_dir)?))
            }
        }
        impl Drop for $name {
            fn drop(&mut self) {
                unsafe { $free(self.0) }
            }
        }
    };
}

/// Text LLM, or a vision-language model (e.g. Qwen4) used text-only; picked from the model folder's contents.
pub struct Llm {
    p: *mut c_void,
    vlm: bool,
}
unsafe impl Send for Llm {} // used from one thread at a time behind a Mutex
impl Llm {
    pub fn new(dir: &str, device: &str, cache_dir: Option<&str>) -> Result<Self> {
        let vlm = std::path::Path::new(dir).join("openvino_vision_embeddings_model.xml").exists();
        let (create, what): (CreateFn, &str) = if vlm {
            (ov_genai_vlm_pipeline_create, "vlm_pipeline_create")
        } else {
            (ov_genai_llm_pipeline_create, "llm_pipeline_create")
        };
        Ok(Self { p: create_pipeline(create, what, dir, device, cache_dir)?, vlm })
    }
}
impl Drop for Llm {
    fn drop(&mut self) {
        unsafe { if self.vlm { ov_genai_vlm_pipeline_free(self.p) } else { ov_genai_llm_pipeline_free(self.p) } }
    }
}
pipeline!(Whisper, ov_genai_whisper_pipeline_create, ov_genai_whisper_pipeline_free);
pipeline!(Tts, ov_genai_text2speech_pipeline_create, ov_genai_text2speech_pipeline_free);

extern "C" fn on_token(s: *const c_char, args: *mut c_void) -> i32 {
    let f = unsafe { &mut *(args as *mut &mut dyn FnMut(&str) -> bool) };
    let keep_going = f(&unsafe { CStr::from_ptr(s) }.to_string_lossy());
    if keep_going { 0 } else { 1 } // RUNNING / STOP
}

impl Llm {
    /// Generate a reply for `messages` ([{role, content}...]); `on_text` gets each streamed piece, return false to stop.
    pub fn chat(&mut self, messages: &serde_json::Value, max_new_tokens: usize, mut on_text: impl FnMut(&str) -> bool) -> Result<()> {
        unsafe {
            let (mut cfg, mut msgs, mut hist, mut ctx, mut res) = (null_mut(), null_mut(), null_mut(), null_mut(), null_mut());
            let get_cfg = if self.vlm { ov_genai_vlm_pipeline_get_generation_config } else { ov_genai_llm_pipeline_get_generation_config };
            ck(get_cfg(self.p, &mut cfg), "get_generation_config")?;
            ov_genai_generation_config_set_max_new_tokens(cfg, max_new_tokens);
            let js = CString::new(messages.to_string())?;
            let extra = CString::new(r#"{"enable_thinking": false}"#)?; // Qwen3/Qwen4: answer directly
            ck(ov_genai_json_container_create_from_json_string(&mut msgs, js.as_ptr()), "messages json")?;
            ck(ov_genai_json_container_create_from_json_string(&mut ctx, extra.as_ptr()), "extra json")?;
            ck(ov_genai_chat_history_create_from_json_container(&mut hist, msgs), "chat_history")?;
            ck(ov_genai_chat_history_set_extra_context(hist, ctx), "extra_context")?;
            let mut f: &mut dyn FnMut(&str) -> bool = &mut on_text;
            let st = Streamer { cb: on_token, args: &mut f as *mut _ as *mut c_void };
            let r = if self.vlm {
                let r = ov_genai_vlm_pipeline_generate_with_history(self.p, hist, std::ptr::null(), 0, cfg, &st, &mut res);
                ov_genai_vlm_decoded_results_free(res);
                r
            } else {
                let r = ov_genai_llm_pipeline_generate_with_history(self.p, hist, cfg, &st, &mut res);
                ov_genai_decoded_results_free(res);
                r
            };
            ov_genai_chat_history_free(hist);
            ov_genai_json_container_free(ctx);
            ov_genai_json_container_free(msgs);
            ov_genai_generation_config_free(cfg);
            ck(r, "llm generate")
        }
    }
}

impl Whisper {
    /// 16 kHz mono PCM -> text.
    pub fn transcribe(&mut self, pcm: &[f32]) -> Result<String> {
        unsafe {
            let mut res = null_mut();
            ck(ov_genai_whisper_pipeline_generate(self.0, pcm.as_ptr(), pcm.len(), std::ptr::null(), &mut res), "whisper")?;
            let mut n = 0usize;
            let r = ov_genai_whisper_decoded_results_get_string(res, null_mut(), &mut n);
            let mut buf = vec![0u8; n.max(1)];
            let r2 = ov_genai_whisper_decoded_results_get_string(res, buf.as_mut_ptr() as *mut c_char, &mut n);
            ov_genai_whisper_decoded_results_free(res);
            ck(r.max(r2), "whisper text")?;
            Ok(CStr::from_bytes_until_nul(&buf).map(|s| s.to_string_lossy().trim().to_string()).unwrap_or_default())
        }
    }
}

/// What the TTS speaks with: a Kokoro voice tensor (voices/*.bin), or a Qwen3-TTS Base voice clone.
pub enum Voice {
    Kokoro(openvino::Tensor),
    Clone(CloneVoice),
}

/// Qwen3-TTS Base voice clone from a short reference recording (24 kHz mono) and its transcript. The first sentence
/// encodes the reference; later sentences reuse the speaker embedding and codec ids it produced (~25% faster).
pub struct CloneVoice {
    cfg: *mut c_void,
    emb: *mut c_void, // null until the first sentence
    text: CString,
    lang: CString,
    _audio: openvino::Tensor,
    pipe: *const c_void, // the Tts this voice is used with, for its default (sampling) settings
}
unsafe impl Send for CloneVoice {} // used from one thread at a time behind a Mutex

impl CloneVoice {
    /// `language`: e.g. "chinese", "english", or "" for auto-detect.
    pub fn new(tts: &Tts, pcm24k: &[f32], transcript: &str, language: &str) -> Result<Self> {
        let mut audio = openvino::Tensor::new(openvino::ElementType::F32, &openvino::Shape::new(&[pcm24k.len() as i64])?)?;
        audio.get_data_mut::<f32>()?.copy_from_slice(pcm24k);
        let mut v = Self { cfg: null_mut(), emb: null_mut(), text: CString::new(transcript)?, lang: CString::new(language)?, _audio: audio, pipe: tts.0 };
        v.cfg = v.config()?;
        ck(unsafe { ov_genai_speech_generation_config_set_ref_audio(v.cfg, v._audio.as_c_ptr() as *const c_void) }, "set_ref_audio")?;
        Ok(v)
    }

    fn config(&self) -> Result<*mut c_void> {
        let mut c = null_mut();
        unsafe {
            // start from the model's generation_config.json: a fresh config decodes greedily, which often gets stuck in silence
            ck(ov_genai_text2speech_pipeline_get_generation_config(self.pipe, &mut c), "speech config")?;
            ck(ov_genai_speech_generation_config_set_ref_text(c, self.text.as_ptr()), "set_ref_text")?;
            if !self.lang.as_bytes().is_empty() {
                ck(ov_genai_speech_generation_config_set_language(c, self.lang.as_ptr()), "set_language")?;
            }
            // Tighten sampling slightly from the model's wide default (temp=0.9, top_p=1.0, top_k=50)
            // so voice-cloned timbre stays faithful and consistent across sentences without end-of-utterance glitches.
            let mut g = null_mut();
            ck(ov_genai_speech_generation_config_get_generation_config(c, &mut g), "get generation config")?;
            let r = [
                ov_genai_generation_config_set_temperature(g, 0.7),
                ov_genai_generation_config_set_top_p(g, 0.9),
                ov_genai_generation_config_set_top_k(g, 30),
                ov_genai_speech_generation_config_set_generation_config(c, g),
                ov_genai_speech_generation_config_set_subtalker_temperature(c, 0.7),
                ov_genai_speech_generation_config_set_subtalker_top_p(c, 0.9),
                ov_genai_speech_generation_config_set_subtalker_top_k(c, 30),
            ];
            ov_genai_generation_config_free(g);
            r.into_iter().try_for_each(|s| ck(s, "set clone sampling"))?;
        }
        Ok(c)
    }

    /// After the first sentence: switch to the encoded reference from `res`.
    fn keep_encoded(&mut self, res: *const c_void) -> Result<()> {
        let (mut emb, mut codes) = (null_mut(), null_mut());
        unsafe {
            if ov_genai_text2speech_decoded_results_get_speaker_embedding(res, &mut emb) != 0
                || ov_genai_text2speech_decoded_results_get_ref_codec_ids(res, &mut codes) != 0
                || emb.is_null()
                || codes.is_null()
            {
                return Ok(()); // keep re-encoding the reference audio each time
            }
            let cfg = self.config()?;
            let r = ov_genai_speech_generation_config_set_ref_codec_ids(cfg, codes);
            ov_tensor_free(codes);
            if r != 0 {
                ov_genai_speech_generation_config_free(cfg);
                ov_tensor_free(emb);
                return Ok(());
            }
            ov_genai_speech_generation_config_free(self.cfg);
            self.cfg = cfg;
            self.emb = emb;
        }
        Ok(())
    }
}

impl CloneVoice {
    /// Cap the codec frames (12 per second) for `text`: the model sometimes keeps generating silence after a
    /// sentence, which costs seconds of CPU and long pauses. ~4 frames per character is about twice normal speech.
    fn cap(&mut self, text: &str) -> Result<()> {
        let n = 24 + 4 * text.chars().count();
        unsafe {
            let mut g = null_mut();
            ck(ov_genai_speech_generation_config_get_generation_config(self.cfg, &mut g), "get generation config")?;
            let r = [ov_genai_generation_config_set_max_new_tokens(g, n), ov_genai_speech_generation_config_set_generation_config(self.cfg, g)];
            ov_genai_generation_config_free(g);
            r.into_iter().try_for_each(|r| ck(r, "set max_new_tokens"))
        }
    }
}

impl Drop for CloneVoice {
    fn drop(&mut self) {
        unsafe {
            ov_genai_speech_generation_config_free(self.cfg);
            if !self.emb.is_null() {
                ov_tensor_free(self.emb);
            }
        }
    }
}

impl Tts {
    /// Text -> (mono f32 speech, sample rate).
    pub fn speak(&mut self, text: &str, voice: &mut Voice) -> Result<(Vec<f32>, u32)> {
        let (pcm, sr) = self.speak_once(text, voice)?;
        // the cloned voice now and then generates only silence for a sentence: try once more
        if matches!(voice, Voice::Clone(_)) && !pcm.iter().any(|x| x.abs() > 0.02) {
            crate::log!("tts: silent output, retrying: {text}");
            return self.speak_once(text, voice);
        }
        Ok((pcm, sr))
    }

    fn speak_once(&mut self, text: &str, voice: &mut Voice) -> Result<(Vec<f32>, u32)> {
        let t = CString::new(text)?;
        if let Voice::Clone(c) = voice {
            c.cap(text)?;
        }
        let (emb, cfg) = match voice {
            Voice::Kokoro(v) => (v.as_c_ptr() as *const c_void, std::ptr::null()),
            Voice::Clone(c) => (c.emb as *const c_void, c.cfg as *const c_void),
        };
        unsafe {
            let (mut res, mut speech) = (null_mut(), null_mut());
            ck(ov_genai_text2speech_pipeline_generate(self.0, t.as_ptr(), emb, cfg, &mut res), "tts")?;
            let mut sr = 0u32;
            let (mut data, mut n) = (null_mut(), 0usize);
            let r = [
                ov_genai_text2speech_decoded_results_get_output_sample_rate(res, &mut sr),
                ov_genai_text2speech_decoded_results_get_speech_at(res, 0, &mut speech),
            ];
            let out = if r == [0, 0] && ov_tensor_data(speech, &mut data) == 0 && ov_tensor_get_size(speech, &mut n) == 0 {
                Ok((std::slice::from_raw_parts(data as *const f32, n).to_vec(), sr))
            } else {
                Err(anyhow::anyhow!("tts output failed {r:?}"))
            };
            if !speech.is_null() {
                ov_tensor_free(speech);
            }
            let kept = match voice {
                Voice::Clone(c) if c.emb.is_null() && out.is_ok() => c.keep_encoded(res),
                _ => Ok(()),
            };
            ov_genai_text2speech_decoded_results_free(res);
            kept?;
            let (pcm, sr) = out?;
            Ok((if matches!(voice, Voice::Clone(_)) { trim_silence(pcm, sr) } else { pcm }, sr))
        }
    }
}

/// Qwen3-TTS pads its output and sometimes pauses for seconds at punctuation: keep 30 ms of silence at each end
/// and shorten every inner pause to at most 200 ms.
pub fn trim_silence(pcm: Vec<f32>, sr: u32) -> Vec<f32> {
    let w = (sr / 100) as usize; // 10 ms windows
    let loud: Vec<bool> = pcm.chunks(w).map(|c| c.iter().any(|x| x.abs() > 0.02)).collect();
    let (Some(first), Some(last)) = (loud.iter().position(|&l| l), loud.iter().rposition(|&l| l)) else { return pcm };
    let (edge, max_gap) = (3, 20); // windows
    let mut out = Vec::with_capacity(pcm.len());
    let mut quiet = 0; // quiet windows in a row so far
    for (i, c) in pcm.chunks(w).enumerate().take(last + edge + 1).skip(first.saturating_sub(edge)) {
        quiet = if loud[i] { 0 } else { quiet + 1 };
        let ahead = loud[i..].iter().position(|&l| l).unwrap_or(usize::MAX); // quiet windows left in this pause, this one included
        if loud[i] || i < first || i > last || quiet <= max_gap / 2 || ahead <= max_gap / 2 {
            out.extend_from_slice(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn trims_and_shortens_pauses() {
        let sr = 1000; // 10-sample windows
        let tone = |ms: usize| vec![0.5f32; ms];
        let pcm = [vec![0.0; 500], tone(100), vec![0.0; 2000], tone(100), vec![0.0; 150], tone(100), vec![0.0; 500]].concat();
        let out = super::trim_silence(pcm, sr);
        // 30 + 100 + 200 (2 s pause shortened) + 100 + 150 (short pause kept) + 100 + 30
        assert_eq!(out.len(), 710);
    }

    #[test]
    fn ov_qwen3_tts_clones_mandarin_voice() {
        let dir = "models/Qwen3-TTS-0.6B-Base-ov";
        if !std::path::Path::new(dir).join("openvino_talker_model.xml").is_file() || !std::path::Path::new("assets/voice/ref.wav").is_file() {
            return;
        }
        let t0 = std::time::Instant::now();
        let mut tts = super::Tts::new(dir, "CPU", None).unwrap();
        let load_s = t0.elapsed().as_secs_f32();
        let (pcm, sr) = crate::read_wav(&std::fs::read("assets/voice/ref.wav").unwrap()).unwrap();
        let pcm24 = crate::resample(&pcm, sr, 24000);
        let ref_txt = std::fs::read_to_string("assets/voice/ref.txt").unwrap();
        let mut voice = super::Voice::Clone(super::CloneVoice::new(&tts, &pcm24, ref_txt.trim(), "chinese").unwrap());
        let t1 = std::time::Instant::now();
        let (out1, out_sr) = tts.speak("你好，我是银月。", &mut voice).unwrap();
        let dt1 = t1.elapsed().as_secs_f32();
        let t2 = std::time::Instant::now();
        let (out2, _) = tts.speak("欢迎来到这里，请问有什么可以帮您？", &mut voice).unwrap();
        let dt2 = t2.elapsed().as_secs_f32();
        let dur1 = out1.len() as f32 / out_sr as f32;
        let dur2 = out2.len() as f32 / out_sr as f32;
        eprintln!("OV Qwen3-TTS CPU: load={load_s:.2}s | s1={dur1:.2}s in {dt1:.2}s ({:.2}x RT) | s2={dur2:.2}s in {dt2:.2}s ({:.2}x RT)", dur1 / dt1, dur2 / dt2);
        assert!(out1.iter().any(|x| x.abs() > 0.02));
        assert!(out2.iter().any(|x| x.abs() > 0.02));
    }
}

/// Load a Kokoro voice file (raw f32 [510, 1, 256]).
pub fn load_voice(path: &str) -> Result<openvino::Tensor> {
    let bytes = std::fs::read(path)?;
    let mut t = openvino::Tensor::new(openvino::ElementType::F32, &openvino::Shape::new(&[510, 1, 256])?)?;
    let dst = t.get_raw_data_mut()?;
    if dst.len() != bytes.len() {
        bail!("{path}: expected {} bytes, got {}", dst.len(), bytes.len());
    }
    dst.copy_from_slice(&bytes);
    Ok(t)
}
