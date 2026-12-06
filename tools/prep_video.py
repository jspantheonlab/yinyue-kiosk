# One-time: turn a half-body clip into a boomerang idle loop (forward then reversed, so it loops without a jump)
# with a smoothed Wav2Lip face box per frame.
# usage: prep_video.py <clip.mp4> <out_dir> [--crop w:h:x:y] [--start s] [--secs s] [--height px]
#                      [--stabilize] [--matte] [--closed-mouth] [--upscale] [--sway deg] [--desnow]
# --desnow:       paint out small bright specks (falling snow, dust, sparkles) that move on their own: a speck must stand out
#                 from its surroundings and be missing from the frames 0.2 s before and after, once those are aligned to
#                 her motion (optical flow), so catchlights and jewellery highlights, which move with her, stay
# --sway:         add a slow body sway (rotation about a point below the frame, in degrees) plus slight breathing,
#                 periodic over the loop so it stays seamless; for clips that are too still (best with --matte)
# --upscale:      Real-ESRGAN x4 (models/esrgan_x4.xml, iGPU) before scaling to --height, for low-res sources such as
#                 generated clips (tools/gen_idle.py); e.g. 768x1024 -> --height 2048
# --stabilize:    shift every frame so the face stays put (removes sway; pair with --matte so the shift is invisible)
# --matte:        cut the person out (BiRefNet via rembg, ~6 s/frame on CPU); writes a<NNNN>.jpg alpha masks and the
#                 server streams with a transparent background
# --closed-mouth: for clips where the person talks, re-render every loop frame through Wav2Lip with silence
#                 (needs ./target/release/avatar built), so the idle loop shows a closed mouth
# writes <out_dir>/NNNN.jpg (+ aNNNN.jpg) and <out_dir>.json ({"frames", "alpha"?, "count", "boxes"}); needs ffmpeg on PATH.
import json, os, subprocess, argparse, glob, cv2, numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("clip"); ap.add_argument("out")
ap.add_argument("--crop", default=None, help="ffmpeg crop w:h:x:y in source pixels")
ap.add_argument("--start", type=float, default=0); ap.add_argument("--secs", type=float, default=6)
ap.add_argument("--height", type=int, default=960)
ap.add_argument("--stabilize", action="store_true"); ap.add_argument("--matte", action="store_true")
ap.add_argument("--closed-mouth", action="store_true"); ap.add_argument("--upscale", action="store_true")
ap.add_argument("--sway", type=float, default=0); ap.add_argument("--desnow", action="store_true")
a = ap.parse_args()
out_dir = os.path.normpath(a.out); name = os.path.basename(out_dir)
os.makedirs(out_dir, exist_ok=True)
for f in glob.glob(os.path.join(out_dir, "*.jpg")): os.remove(f)

# forward frames at 25 fps
vf = (f"crop={a.crop}," if a.crop else "") + ("" if a.upscale else f"scale=-2:{a.height},") + "fps=25"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(a.start), "-t", str(a.secs), "-i", a.clip, "-vf", vf,
                "-q:v", "2", os.path.join(out_dir, "src%04d.jpg")], check=True)
src = sorted(glob.glob(os.path.join(out_dir, "src*.jpg")))
fwd = [cv2.imread(f) for f in src]
for f in src: os.remove(f)

def desnow(ims, d=5):
    g = [cv2.cvtColor(i, cv2.COLOR_BGR2GRAY) for i in ims]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    h, w = g[0].shape; gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    blur = [cv2.GaussianBlur(x, (5, 5), 0) for x in g]
    out, total = [], 0
    for t in range(len(g)):
        top = g[t].astype(np.int16) - cv2.morphologyEx(g[t], cv2.MORPH_OPEN, K)  # brighter than its surroundings
        nb = []
        for j in (t - d, t + d):
            if 0 <= j < len(g):
                f = dis.calc(blur[t], blur[j], None)  # frame j moved onto frame t
                nb.append(cv2.remap(g[j], gx + f[..., 0], gy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.int16))
        m = ((top > 12) & (g[t] - np.max(nb, 0) > 12)).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        keep = np.zeros(n, bool); keep[1:] = (st[1:, 4] <= 70) & (np.maximum(st[1:, 2], st[1:, 3]) <= 11)  # specks only, not strands
        m = cv2.dilate(keep[lab].astype(np.uint8) * 255, np.ones((5, 5)))
        total += keep.sum(); out.append(cv2.inpaint(ims[t], m, 3, cv2.INPAINT_TELEA))
    print(f"desnow: {total} specks removed in {len(ims)} frames")
    return out

if a.desnow:
    fwd = desnow(fwd)
if a.upscale:
    import openvino as ov
    core = ov.Core(); m = core.read_model("models/esrgan_x4.xml")
    m.reshape([1, 3, *fwd[0].shape[:2]])  # the IR is saved at 96x96 for the lip-sync path
    sr = core.compile_model(m, "GPU")
    def up(im):
        x = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
        y = (sr(x)[0][0].transpose(1, 2, 0).clip(0, 1) * 255).round().astype(np.uint8)
        w = round(im.shape[1] * a.height / im.shape[0]) & ~1
        return cv2.resize(cv2.cvtColor(y, cv2.COLOR_RGB2BGR), (w, a.height), interpolation=cv2.INTER_AREA)
    fwd = [up(im) for im in fwd]
H, W = fwd[0].shape[:2]

cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
def faces(frames):
    raw = []
    for im in frames:
        r = cc.detectMultiScale(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(64, 64))
        raw.append(max(r, key=lambda b: b[2] * b[3]) if len(r) else None)
    found = [i for i, r in enumerate(raw) if r is not None]
    assert len(found) > len(frames) * 0.8, f"face found in only {len(found)}/{len(frames)} frames"
    b = np.array([raw[i] if raw[i] is not None else raw[min(found, key=lambda j: abs(j - i))] for i in range(len(frames))], float)
    k = min(5, len(b) // 4); pad = np.concatenate([b[k:0:-1], b, b[-2:-k - 2:-1]])  # mirror ends: the loop plays back and forth
    return np.stack([np.convolve(pad[:, c], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in range(4)], 1), len(found)

alpha = None
if a.matte:
    from rembg import remove, new_session
    from PIL import Image
    sess = new_session("birefnet-general")
    alpha = [np.array(remove(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), session=sess, only_mask=True)).astype(np.float32)
             for im in fwd]
    alpha = [np.mean(alpha[max(0, i - 1):i + 2], 0) for i in range(len(alpha))]  # 3-frame average: less edge flicker

boxes, n_found = faces(fwd)
if a.stabilize:
    cx, cy = boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2
    dx, dy = cx.mean() - cx, cy.mean() - cy
    # shift, then crop away the widest shift on each side and scale back, so no empty border shows
    l, r, t, b = max(0, dx.max()), max(0, -dx.min()), max(0, dy.max()), max(0, -dy.min())
    s = max(W / (W - l - r), H / (H - t - b))
    cw, ch = W / s, H / s; x0, y0 = l + (W - l - r - cw) / 2, t + (H - t - b - ch) / 2
    def warp(im, i, interp):
        M = np.float32([[s, 0, s * (dx[i] - x0)], [0, s, s * (dy[i] - y0)]])
        return cv2.warpAffine(im, M, (W, H), flags=interp, borderMode=cv2.BORDER_REPLICATE)
    fwd = [warp(im, i, cv2.INTER_CUBIC) for i, im in enumerate(fwd)]
    if alpha is not None:
        alpha = [warp(m, i, cv2.INTER_LINEAR) for i, m in enumerate(alpha)]
    boxes, n_found = faces(fwd)
    print(f"stabilized: max shift x {dx.max() - dx.min():.0f}px y {dy.max() - dy.min():.0f}px, zoom {s:.3f}")

if alpha is not None:  # remove the old background's colour from soft edges, and trim faint fringes
    for i, im in enumerate(fwd):
        m = alpha[i] / 255.0
        solid = (m > 0.9).astype(np.float32)
        den = cv2.blur(solid, (31, 31))[..., None]
        fg = cv2.blur(im.astype(np.float32) * solid[..., None], (31, 31)) / np.maximum(den, 1e-3)
        w = np.where(den > 1e-3, np.clip((m - 0.9) / 0.1, 0, 1)[..., None], 1.0)  # edge pixels take nearby solid colour
        fwd[i] = (im * w + fg * (1 - w)).clip(0, 255).astype(np.uint8)
        alpha[i] = np.clip((m - 0.08) / 0.84, 0, 1) * 255

# boomerang order: forward, then reversed without repeating the end frames
order = list(range(len(fwd))) + list(range(len(fwd) - 2, 0, -1))
out = []
for n, i in enumerate(order, 1):
    im, m, (x, y, w, h) = fwd[i], alpha[i] if alpha is not None else None, boxes[i]
    if a.sway:
        ph = 2 * np.pi * (n - 1) / len(order)  # one full sway per loop, plus a smaller half-period wobble so it looks less mechanical
        M = cv2.getRotationMatrix2D((W / 2, H * 1.15), a.sway * (np.sin(ph) + 0.3 * np.sin(2 * ph + 1)), 1 + 0.004 * np.sin(3 * ph))
        im = cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if m is not None:
            m = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        k = np.hypot(M[0, 0], M[0, 1])
        cx, cy = M @ [x + w / 2, y + h / 2, 1]
        x, y, w, h = cx - w * k / 2, cy - h * k / 2, w * k, h * k
    cv2.imwrite(os.path.join(out_dir, f"{n:04d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if m is not None:
        cv2.imwrite(os.path.join(out_dir, f"a{n:04d}.jpg"), np.clip(m, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
    out.append([int(max(0, x)), int(max(0, y)), int(min(W, x + w)), int(min(H, y + h * 1.1))])  # +10% chin pad
meta = {"frames": f"{name}/%04d.jpg", "count": len(order), "boxes": out}
if alpha is not None:
    meta["alpha"] = f"{name}/a%04d.jpg"
json.dump(meta, open(out_dir + ".json", "w"))

if a.closed_mouth:
    tmp = out_dir + "_tmp"; os.makedirs(tmp, exist_ok=True)
    silence, video = os.path.join(tmp, "silence.wav"), os.path.join(tmp, "closed.mp4")
    secs = len(order) / 25 + 0.3  # a few extra frames; Wav2Lip's frame count runs slightly short
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", f"{secs:.2f}", silence], check=True)
    subprocess.run(["./target/release/avatar", "render", out_dir + ".json", silence, video], check=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", video, "-frames:v", str(len(order)), "-q:v", "2", os.path.join(out_dir, "%04d.jpg")], check=True)
    for f in glob.glob(os.path.join(tmp, "*")): os.remove(f)
    os.rmdir(tmp)
print(f"{len(order)} frames, face found in {n_found}/{len(fwd)}, first box {out[0]}, image {fwd[0].shape}, alpha {alpha is not None}")
