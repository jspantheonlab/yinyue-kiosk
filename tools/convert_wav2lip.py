# One-time: Wav2Lip GAN .pth -> OpenVINO IR (dynamic batch). Run with -I-free venv python from repo root.
import sys, torch, openvino as ov
sys.path.insert(0, "third_party/Wav2Lip")
from models import Wav2Lip
m = Wav2Lip()
sd = torch.load("models/src/checkpoints/wav2lip_gan.pth", map_location="cpu", weights_only=False)["state_dict"]
m.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
m.eval()
ex = (torch.zeros(4, 1, 80, 16), torch.zeros(4, 6, 96, 96))
ovm = ov.convert_model(m, example_input=ex, input=[[-1, 1, 80, 16], [-1, 6, 96, 96]])
for port, name in zip(ovm.inputs, ["audio", "face"]):
    port.get_tensor().set_names({name})
ovm.outputs[0].get_tensor().set_names({"out"})
ov.save_model(ovm, "models/wav2lip_gan.xml")  # FP16-compressed weights by default
with torch.no_grad():
    a, f = torch.rand(*ex[0].shape), torch.rand(*ex[1].shape)
    ref = m(a, f).numpy()
got = ov.Core().compile_model("models/wav2lip_gan.xml", "CPU")([a.numpy(), f.numpy()])[0]
print("max abs diff", abs(ref - got).max(), got.shape)
