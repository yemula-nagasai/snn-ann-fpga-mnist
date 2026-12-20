"""
board_test.py -- measures the accuracy ON THE BOARD.
Sends the 1000 test images (out784/board_test_images.bin, 784 bytes each)
to the Nexys A7 and reads back the digit the board sends after each image.

    pip install pyserial
    python board_test.py COM5            (Windows; see Device Manager for the port)
    python board_test.py COM5 100        (only the first 100 images)

Close Tera Term first (only one program can open the COM port).
At 115200 baud one image takes 68 ms, so 1000 images take about 75 s.
"""
import sys, os, time
import serial

port = sys.argv[1] if len(sys.argv) > 1 else "COM5"
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data = open(os.path.join(root, "out784", "board_test_images.bin"), "rb").read()
lab = [list(map(int, l.split())) for l in open(os.path.join(root, "out784", "board_test_labels.txt"))]
N = min(nmax, len(data) // 784)

s = serial.Serial(port, 115200, timeout=2)
time.sleep(0.5); s.reset_input_buffer()
ok = same_snn = same_ann = 0; got = []
t0 = time.time()
for n in range(N):
    s.write(data[n * 784:(n + 1) * 784])
    line = s.readline().decode(errors="ignore").strip()
    d = int(line) if line.isdigit() else -1
    got.append(d)
    ok += d == lab[n][0]; same_snn += d == lab[n][1]; same_ann += d == lab[n][2]
    if (n + 1) % 100 == 0 or n < 5:
        print(f"image {n+1:4d}: board {d}, label {lab[n][0]}   accuracy so far {100*ok/(n+1):.2f}%")
s.close()
print(f"\nBOARD RESULT: {ok}/{N} correct = {100*ok/N:.2f}%   ({time.time()-t0:.0f} s)")
print(f"same digit as the Python SNN model: {same_snn}/{N},  as the Python ANN model: {same_ann}/{N}")
with open(os.path.join(root, "board_result.txt"), "w") as f:
    f.write(f"board accuracy {ok}/{N} = {100*ok/N:.2f}%\n")
    f.writelines(f"{n} {lab[n][0]} {got[n]}\n" for n in range(N))
print("written board_result.txt")
