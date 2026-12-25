//! Pure-Rust Apple Silicon Metal GPU inference (zero Python, zero subprocesses):
//! - LLM: `candle-transformers` quantized Qwen3 (`Qwen3-1.7B-Q4_K_M.gguf`) with streaming ChatML decode
//! - TTS: `talechime-qwen3-tts` (`Qwen3-TTS-12Hz-0.6B-Base`, BF16 Metal) with cached ICL voice-clone prompt
use anyhow::{Context, Result};
use candle_core::{quantized::gguf_file, Device, Tensor};
use candle_transformers::generation::{LogitsProcessor, Sampling};
use candle_transformers::models::quantized_qwen3::ModelWeights;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use talechime_qwen3_tts::{audio::load_wav, Language, Qwen3TTS, SynthesisOptions, VoiceClonePrompt};
use tokenizers::Tokenizer;

// Serialize Metal command-buffer submissions across LLM, TTS, Wav2Lip, and ASR to prevent GPU contention.
pub(crate) static METAL_LOCK: Mutex<()> = Mutex::new(());
static SEED_SEQ: AtomicU64 = AtomicU64::new(42);

/// Metal GPU on physical Apple Silicon (macOS / iPhone 15 Pro Max / iPhone Duo), falling back to CPU on iOS Simulator.
pub(crate) fn metal_device() -> Device {
    Device::new_metal(0).unwrap_or(Device::Cpu)
}

pub const DEFAULT_LLM_GGUF: &str = "models/Qwen3-1.7B-Q4_K_M.gguf";
pub const DEFAULT_LLM_TOKENIZER: &str = "models/Qwen3-1.7B-tokenizer.json";
pub const DEFAULT_TTS_DIR: &str = "models/Qwen3-TTS-12Hz-0.6B-Base";

pub struct MetalLlm {
    model: ModelWeights,
    tok: Tokenizer,
    device: Device,
    eos_ids: Vec<u32>,
}

fn format_qwen3_chat(messages: &serde_json::Value) -> String {
    let mut out = String::new();
    if let Some(arr) = messages.as_array() {
        for m in arr {
            let role = m["role"].as_str().unwrap_or("user");
            let content = m["content"].as_str().unwrap_or("");
            out.push_str("<|im_start|>");
            out.push_str(role);
            out.push('\n');
            out.push_str(content);
            out.push_str("<|im_end|>\n");
        }
    }
    // Disable Qwen3 thinking blocks so the first spoken clause streams immediately.
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    out
}

impl MetalLlm {
    pub fn new(gguf_path: &str, tok_path: &str) -> Result<Self> {
        let _guard = METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device = metal_device();
        let mut f = std::fs::File::open(gguf_path).with_context(|| format!("opening {gguf_path}"))?;
        let ct = gguf_file::Content::read(&mut f).with_context(|| format!("reading GGUF {gguf_path}"))?;
        let mut model = ModelWeights::from_gguf(ct, &mut f, &device).context("loading Qwen3 GGUF on Metal")?;
        let tok = Tokenizer::from_file(tok_path).map_err(|e| anyhow::anyhow!("loading tokenizer {tok_path}: {e}"))?;
        let eos_ids: Vec<u32> = ["<|im_end|>", "<|endoftext|>"]
            .into_iter()
            .filter_map(|t| tok.token_to_id(t))
            .collect();
        // Warm Metal MSL shaders with a 1-token forward pass so Turn 1 TTFT is ~0.1 s.
        let warm = Tensor::new(&[151644u32], &device)?.unsqueeze(0)?;
        let _ = model.forward(&warm, 0)?;
        model.clear_kv_cache();
        Ok(Self { model, tok, device, eos_ids })
    }

    pub fn chat(&mut self, messages: &serde_json::Value, max_new_tokens: usize, mut on_text: impl FnMut(&str) -> bool) -> Result<()> {
        let _guard = METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        self.model.clear_kv_cache();
        let prompt = format_qwen3_chat(messages);
        let ids: Vec<u32> = self
            .tok
            .encode(prompt.as_str(), true)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?
            .get_ids()
            .to_vec();
        if ids.is_empty() {
            return Ok(());
        }
        let seed = SEED_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut lp = LogitsProcessor::from_sampling(seed, Sampling::TopP { temperature: 0.3, p: 0.9 });

        let input = Tensor::new(ids.as_slice(), &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&input, 0)?.squeeze(0)?;
        let mut next = lp.sample(&logits)?;
        let mut pos = ids.len();
        let mut generated = Vec::with_capacity(max_new_tokens.min(256));
        let mut emitted = String::new();

        for _ in 0..max_new_tokens {
            if self.eos_ids.contains(&next) {
                break;
            }
            generated.push(next);
            let decoded = self.tok.decode(&generated, true).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
            // Wait for complete multi-byte UTF-8 sequences before emitting to avoid U+FFFD splits.
            if decoded.len() > emitted.len() && !decoded.ends_with('\u{FFFD}') {
                let piece = &decoded[emitted.len()..];
                let keep_going = on_text(piece);
                emitted = decoded;
                if !keep_going {
                    return Ok(());
                }
            }
            let inp = Tensor::new(&[next], &self.device)?.unsqueeze(0)?;
            let logits = self.model.forward(&inp, pos)?.squeeze(0)?;
            pos += 1;
            next = lp.sample(&logits)?;
        }
        let decoded = self.tok.decode(&generated, true).map_err(|e| anyhow::anyhow!("decode: {e}"))?;
        if decoded.len() > emitted.len() {
            let _ = on_text(&decoded[emitted.len()..]);
        }
        Ok(())
    }
}

pub struct MetalTts {
    tts: Qwen3TTS,
    prompt: VoiceClonePrompt,
    lang: Language,
}

impl MetalTts {
    pub fn new(model_dir: &str, ref_wav: &str, ref_text: &str, lang: &str) -> Result<Self> {
        let _guard = METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let device = metal_device();
        let tts = Qwen3TTS::from_pretrained(model_dir, device).with_context(|| format!("loading Qwen3-TTS from {model_dir}"))?;
        let ref_audio = load_wav(ref_wav).with_context(|| format!("loading voice ref {ref_wav}"))?;
        let prompt = tts
            .create_voice_clone_prompt(&ref_audio, Some(ref_text.trim()))
            .context("encoding voice clone reference")?;
        let language = match lang.trim().to_ascii_lowercase().as_str() {
            "en" | "english" => Language::English,
            _ => Language::Chinese,
        };
        let mut me = Self { tts, prompt, lang: language };
        // Warm Metal TTS shaders once during startup so Turn 1 speaks immediately.
        let _ = me.speak_inner("你好。")?;
        Ok(me)
    }

    fn speak_inner(&mut self, text: &str) -> Result<(Vec<f32>, u32)> {
        let mut opts = SynthesisOptions::default();
        // Tighter sampling keeps younger-age 銀月 voice timbre consistent across sentences.
        opts.temperature = 0.7;
        opts.top_p = 0.9;
        opts.top_k = 30;
        // Cap codec frames (12.5 Hz, ~5 frames/char + 32 base) to avoid runaway silence tails.
        opts.max_length = (32 + 5 * text.chars().count()).min(450);
        let audio = self
            .tts
            .synthesize_voice_clone(text, &self.prompt, self.lang, Some(opts))
            .context("Metal Qwen3-TTS synthesis")?;
        Ok((crate::trim_silence(audio.samples, audio.sample_rate), audio.sample_rate))
    }

    pub fn speak(&mut self, text: &str) -> Result<(Vec<f32>, u32)> {
        let _guard = METAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (pcm, sr) = self.speak_inner(text)?;
        if !pcm.iter().any(|x| x.abs() > 0.02) {
            crate::log!("tts (metal): silent output, retrying: {text}");
            return self.speak_inner(text);
        }
        Ok((pcm, sr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn formats_qwen3_chatml_without_thinking() {
        let msgs = serde_json::json!([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"}
        ]);
        let s = format_qwen3_chat(&msgs);
        assert!(s.starts_with("<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"));
        assert!(s.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn metal_llm_and_tts_smoke() {
        if !Path::new(DEFAULT_LLM_GGUF).is_file() || !Path::new(DEFAULT_LLM_TOKENIZER).is_file() {
            return;
        }
        let mut llm = MetalLlm::new(DEFAULT_LLM_GGUF, DEFAULT_LLM_TOKENIZER).unwrap();
        let msgs = serde_json::json!([
            {"role": "system", "content": "你是银月，用一句话简短中文回答。"},
            {"role": "user", "content": "你好。"}
        ]);
        let mut out = String::new();
        llm.chat(&msgs, 48, |p| {
            out.push_str(p);
            true
        })
        .unwrap();
        assert!(!out.trim().is_empty(), "Metal LLM produced empty output");

        if !Path::new(DEFAULT_TTS_DIR).join("model.safetensors").is_file() || !Path::new("assets/voice/ref.wav").is_file() {
            return;
        }
        let ref_txt = std::fs::read_to_string("assets/voice/ref.txt").unwrap();
        let mut tts = MetalTts::new(DEFAULT_TTS_DIR, "assets/voice/ref.wav", &ref_txt, "chinese").unwrap();
        let (pcm, sr) = tts.speak("你好，我是银月。").unwrap();
        assert_eq!(sr, 24000);
        assert!(pcm.iter().any(|x| x.abs() > 0.02));
    }
}
