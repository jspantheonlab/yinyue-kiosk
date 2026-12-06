# One-time: Real-ESRGAN realesr-general-x4v3 (SRVGGNetCompact, BSD-3) -> models/esrgan_x4.xml, input [B,3,96,96] RGB 0..1.
import torch, torch.nn as nn, torch.nn.functional as F, openvino as ov

class SRVGGNetCompact(nn.Module):  # same layer layout as basicsr/realesrgan so the state dict loads as-is
    def __init__(s, feat=64, conv=32, up=4):
        super().__init__(); s.up = up
        b = [nn.Conv2d(3, feat, 3, 1, 1), nn.PReLU(feat)]
        for _ in range(conv): b += [nn.Conv2d(feat, feat, 3, 1, 1), nn.PReLU(feat)]
        b += [nn.Conv2d(feat, 3 * up * up, 3, 1, 1)]
        s.body = nn.ModuleList(b); s.upsampler = nn.PixelShuffle(up)
    def forward(s, x):
        o = x
        for m in s.body: o = m(o)
        return s.upsampler(o) + F.interpolate(x, scale_factor=s.up, mode="nearest")

m = SRVGGNetCompact()
sd = torch.load("models/src/realesr-general-x4v3.pth", map_location="cpu")
m.load_state_dict(sd.get("params", sd)); m.eval()
x = torch.rand(1, 3, 96, 96)
ovm = ov.convert_model(m, example_input=x, input=[([-1, 3, 96, 96], ov.Type.f32)])
ov.save_model(ovm, "models/esrgan_x4.xml")
y = ov.compile_model(ovm, "CPU")(x.numpy())[0]
print("max diff vs torch", abs(y - m(x).detach().numpy()).max(), y.shape)
