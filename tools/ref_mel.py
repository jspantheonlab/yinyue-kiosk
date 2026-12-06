# Dump Wav2Lip's reference mel for a wav, to check the Rust mel port.
import sys, numpy as np
sys.path.insert(0, "third_party/Wav2Lip")
import librosa, audio
_mel = librosa.filters.mel
librosa.filters.mel = lambda sr, n_fft, **k: _mel(sr=sr, n_fft=n_fft, **k)  # old positional API
m = audio.melspectrogram(audio.load_wav(sys.argv[1], 16000))
np.save(sys.argv[2], m.astype(np.float32)); print(m.shape, m.min(), m.max())
