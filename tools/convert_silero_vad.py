#!/usr/bin/env python3
"""Download Silero VAD v5 (16 kHz ONNX) and convert it to compact OpenVINO IR (models/silero_vad.{xml,bin})."""
import tempfile
import urllib.request
from pathlib import Path
import openvino as ov

URL = "https://huggingface.co/istupakov/silero-vad-onnx/resolve/main/silero_vad_16k_op15.onnx"
OUT = Path(__file__).resolve().parent.parent / "models" / "silero_vad.xml"
OUT.parent.mkdir(parents=True, exist_ok=True)
with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
    urllib.request.urlretrieve(URL, f.name)
    model = ov.convert_model(f.name)
    ov.save_model(model, str(OUT))
print(f"saved {OUT} ({OUT.with_suffix('.bin').stat().st_size // 1024} KB)")
