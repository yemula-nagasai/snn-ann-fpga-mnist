"""
make_bin.py -- turns your own photo of a digit into a 784-byte .bin file
for Tera Term (same layout as MNIST: white digit on black, 20x20 box
centred in 28x28).

    python make_bin.py my_digit.jpg          -> my_digit.bin + my_digit_28x28.png
"""
import sys, os
import numpy as np
from PIL import Image, ImageOps

p = sys.argv[1]
im = ImageOps.grayscale(Image.open(p))
a = np.asarray(im, np.float32)
if a.mean() > 127:                      # dark digit on light paper -> invert
    a = 255 - a
a = np.where(a > 0.5 * a.max(), a, 0)   # remove the background
ys, xs = np.nonzero(a)
a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
h, w = a.shape; s = 20.0 / max(h, w)
small = Image.fromarray(a.astype(np.uint8)).resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR)
out = np.zeros((28, 28), np.uint8)
sh, sw = small.size[1], small.size[0]
y0, x0 = (28 - sh) // 2, (28 - sw) // 2
out[y0:y0 + sh, x0:x0 + sw] = np.asarray(small)
# move the centre of mass to the middle (as MNIST does)
cy, cx = np.array(np.nonzero(out)).mean(1).round().astype(int)
out = np.roll(out, (14 - cy, 14 - cx), axis=(0, 1))
out = (out.astype(np.float32) * 255 / max(1, out.max())).astype(np.uint8)
base = os.path.splitext(p)[0]
open(base + ".bin", "wb").write(out.tobytes())
Image.fromarray(out).resize((140, 140), Image.NEAREST).save(base + "_28x28.png")
print(f"wrote {base}.bin (784 bytes) and {base}_28x28.png")
