# Fast, Low-Energy Spiking Neural Network on FPGA vs. ANN (Nexys A7)

A 784–256–10 **spiking neural network (SNN)** for 28×28 handwritten digits on the
Digilent **Nexys A7 (Artix-7 XC7A100T)**, compared with a **baseline SNN** and an
**ANN** of the same size on the same board.

The SNN uses four ideas to remove the time-step problem of SNNs:

1. **Parallel update** – one 2048-bit weight row updates all 256 hidden neurons in one cycle
2. **Event-driven processing** – only inputs/hidden neurons that spike are processed
3. **Memory enable** – the weight BRAM is read only when a spike is present
4. **Early exit** – stop when the best output leads the second by ≥ 2.0 (min. 2 steps)

![SNN architecture](docs/snn_arch.png)

## Results (100 MHz, Vivado 2023.2, power from post-implementation SAIF)

| | Baseline SNN | **Proposed SNN** | ANN (32 DSP) |
|---|---|---|---|
| Accuracy (10,360 test images) | 98.50 % | **98.48 %** | 98.70 % |
| Avg. time steps | 32 | **2.60** | – |
| Latency / image | 65.47 ms | **3.96 µs** | 65.76 µs |
| LUTs / FFs | 685 / 845 | 14,742 / 8,464 | 2,082 / 2,569 |
| BRAM / DSP | 60.5 / 0 | 60 / **0** | 67 / 32 |
| Dynamic power (chip / core) | 39 / 30 mW | 142 / 133 mW | 157 / 149 mW |
| **Core energy / image** | 1,964 µJ | **0.53 µJ** | 9.80 µJ |
| Board test (25 images) | – | 25 / 25 | 25 / 25 |

The proposed SNN is **16,545× faster** than the baseline SNN and uses **18.6× less energy than the ANN**.
Data: MNIST + scikit-learn digits (enlarged to 28×28).

![Waveform](docs/wave_snn_fast.png)

## Folder structure

| Folder | Contents |
|---|---|
| `rtl/` | Verilog: `snn_core_fast.v` (proposed), `snn_core_base.v` (baseline), `ann_core.v`, UART top level, testbenches, `nexys_a7.xdc` |
| `vivado/` | `make_project.tcl` (create + build), `saif_record.tcl`, `reports.tcl`, `wave.tcl` |
| `colab/` | `train_784.py` – training (PyTorch) and export of weights / test files |
| `out784/` | Trained 8-bit weights (`.hex`), test vectors, `results.txt`, Tera Term image files |
| `tools/` | `board_test.py` (UART test with pyserial), `make_bin.py` (photo → 784-byte file), `energy.py` |
| `docs/` | Architecture, datapath, flowchart, waveforms, accuracy plot |

## How to run

**1. Build in Vivado (Tcl console):**
```tcl
set core snn_fast      ;# or snn_base, ann
set extra {}
set run_all 1
source <path>/vivado/make_project.tcl
```
Optional ablation: `set extra {EARLY_EXIT=0}` (also `MEM_ENABLE=0`, `EVENT_DRIVEN=0`).

**2. Power with SAIF:** Run Post-Implementation Functional Simulation, then
```tcl
set window_us 0        ;# use 200 for snn_base
source <path>/vivado/saif_record.tcl
```
close the simulation and `source <path>/vivado/reports.tcl`.

**3. Board test:** program the bitstream, then
```
python tools/board_test.py COM5
```
or send a 784-byte file from `out784/teraterm/` with Tera Term (115200 baud, 8N1).
The digit is shown on the 7-segment display and LEDs; BTNC re-classifies the stored image.

**4. Retrain (optional):** run `colab/train_784.py` in Google Colab and copy the new `out784/` folder.

## Authors
Yemula NagaSai, MTech VLSI Design & Embedded Systems, Dept. of ECE, NIT Rourkela, India.
