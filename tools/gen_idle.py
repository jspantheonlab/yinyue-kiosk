# One-time: generate an idle clip of the avatar from one still with an image-to-video model (LTX-Video on OpenVINO GenAI).
# usage: gen_idle.py <model_dir> <still.jpg> <out.mp4> [--frames 97] [--width 768] [--height 1024] [--steps 30] [--seed 1] [--device CPU]
# The result goes through prep_video.py like any recorded clip (e.g. --matte --closed-mouth). Needs ffmpeg on PATH.
import argparse, subprocess, time, numpy as np, openvino as ov, openvino_genai as g
from PIL import Image

PROMPT = ("A woman with long silver hair and fox ears stands still facing the camera, calm and relaxed. She breathes gently, "
          "blinks slowly and her hair sways slightly. Her lips stay closed with a soft smile. Static camera, locked-off shot, "
          "plain dark background, high detail, smooth motion.")
NEG = ("talking, open mouth, camera movement, zoom, pan, shaking, head turning, walking, gestures, hands, "
       "worst quality, blurry, distorted face, deformed, flicker, jitter")

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("still"); ap.add_argument("out")
ap.add_argument("--frames", type=int, default=97); ap.add_argument("--width", type=int, default=768)
ap.add_argument("--height", type=int, default=1024); ap.add_argument("--steps", type=int, default=30)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--device", default="CPU")
ap.add_argument("--prompt", default=PROMPT)
a = ap.parse_args()

pic = Image.open(a.still).convert("RGB").resize((a.width, a.height), Image.LANCZOS)
pipe = g.Image2VideoPipeline(a.model, a.device)
t0 = time.time()
res = pipe.generate(ov.Tensor(np.array(pic)), a.prompt, negative_prompt=NEG, width=a.width, height=a.height,
                    num_frames=a.frames, num_inference_steps=a.steps, guidance_scale=3.0, frame_rate=25,
                    generator=g.CppStdGenerator(a.seed),
                    callback=lambda s, n, _: print(f"step {s + 1}/{n} {time.time() - t0:.0f}s", flush=True) and False)
v = np.asarray(res.video.data)  # [videos, frames, H, W, 3] uint8
v = v.reshape(-1, *v.shape[-3:])
ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{v.shape[2]}x{v.shape[1]}",
                       "-r", "25", "-i", "-", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
ff.stdin.write(np.ascontiguousarray(v).tobytes()); ff.stdin.close(); ff.wait()
print(f"wrote {a.out}: {v.shape[0]} frames {v.shape[2]}x{v.shape[1]} in {time.time() - t0:.0f}s")
