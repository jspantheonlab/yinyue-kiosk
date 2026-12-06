# One-time: detect the face in an avatar image, write <img>.json with the Wav2Lip crop box.
import sys, json, cv2
img_path = sys.argv[1]
img = cv2.imread(img_path)
cc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = cc.detectMultiScale(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(64, 64))
assert len(faces), "no face found"
x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
pad_bottom = int(h * 0.1)  # Wav2Lip default pads=[0,10,0,0] includes chin
box = [int(x), int(y), int(x + w), int(min(img.shape[0], y + h + pad_bottom))]
json.dump({"image": img_path.split("/")[-1], "box": box}, open(img_path.rsplit(".", 1)[0] + ".json", "w"))
print(box, img.shape)
