# Benchmark MeloTTS-Chinese + OpenVoice v2 tone-colour conversion to the voice in assets/voice/ref.wav (PyTorch, CPU).
# usage: third_party/ov-voice-venv/bin/python tools/openvoice_test.py <out_dir>
import sys, os, time, torch, numpy as np, soundfile as sf
from melo.api import TTS
from openvoice.api import ToneColorConverter

out = sys.argv[1]; os.makedirs(out, exist_ok=True)
torch.set_num_threads(int(os.environ.get("NT", "8")))
TEXTS = ["你好呀，我是銀月，你的数字助手。今天想聊点什么？",
         "最近的咖啡店就在商场一楼，出门右转走大概五十米就到了。",
         "没问题，我帮你查一下，请稍等片刻。"]
t = time.time()
melo = TTS(language="ZH", device="cpu", config_path="models/MeloTTS-Chinese/config.json", ckpt_path="models/MeloTTS-Chinese/checkpoint.pth")
conv = ToneColorConverter("models/OpenVoiceV2/converter/config.json", device="cpu", enable_watermark=False)
conv.load_ckpt("models/OpenVoiceV2/converter/checkpoint.pth")
src_se = torch.load("models/OpenVoiceV2/base_speakers/ses/zh.pth", map_location="cpu")
tgt_se = conv.extract_se(["assets/voice/ref.wav"])
print(f"load {time.time() - t:.1f}s")
spk = melo.hps.data.spk2id["ZH"]
for i, text in enumerate(TEXTS * 2):
    t0 = time.time()
    wav = melo.tts_to_file(text, spk, None, speed=1.0, quiet=True)
    t1 = time.time()
    sf.write(f"{out}/base{i}.wav", wav, melo.hps.data.sampling_rate)
    conv.convert(f"{out}/base{i}.wav", src_se, tgt_se, output_path=f"{out}/clone{i}.wav")
    t2 = time.time()
    dur = len(wav) / melo.hps.data.sampling_rate
    print(f"{i}: {dur:.1f}s audio: melo {t1 - t0:.2f}s + convert {t2 - t1:.2f}s = x{dur / (t2 - t0):.1f} real time")
