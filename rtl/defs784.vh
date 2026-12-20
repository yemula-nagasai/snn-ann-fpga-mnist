//============================================================================
// defs784.vh -- settings shared by all 784-256-10 cores.
// Every value can be overridden from the command line, e.g.
//   iverilog -DEARLY_EXIT=0 ...      synth_design -verilog_define EARLY_EXIT=0
//============================================================================
`ifndef DEFS784_VH
`define DEFS784_VH

// mem_paths.vh is written by vivado/make_project.tcl with ABSOLUTE paths to
// the .hex files and the trained early-exit setting (empty by default).
`include "mem_paths.vh"

`define NPIX      784          // 28 x 28 input image
`define NROW      49           // image stored as 49 rows of 16 pixels (128 bit)
`define NHID      256          // hidden neurons
`define NOUT      10           // output neurons

//---------------------------------------------------------------------------
// SNN (snn_core_fast.v and snn_core_base.v)
//---------------------------------------------------------------------------
`ifndef TSTEPS
  `define TSTEPS  32           // maximum time steps per image
`endif
`define VTH       256          // threshold 1.0 (W1 weights are int8 / 256)
`define VHW       20           // hidden membrane width (signed)
`define VOW       24           // output membrane width (signed)

// ---- the four ideas, each can be switched off for the ablation ----------
// Idea 1 (parallel) = snn_core_fast.v itself; snn_core_base.v has none.
`ifndef EVENT_DRIVEN
  `define EVENT_DRIVEN 1       // idea 2: process only inputs that spiked
`endif
`ifndef MEM_ENABLE
  `define MEM_ENABLE   1       // idea 3: read weight memory only on a spike
`endif
`ifndef EARLY_EXIT
  `define EARLY_EXIT   1       // idea 4: stop when the answer is clear
`endif
// early-exit setting chosen on validation images by train_784.py
// (copy the two lines from out784/snn_defs_trained.vh if they differ)
`ifndef EE_MIN_T
  `define EE_MIN_T     2
`endif
`ifndef EE_MARGIN
  `define EE_MARGIN    128     // W2 units (int8 / 64): 128 = 2.0
`endif

//---------------------------------------------------------------------------
// ANN (ann_core.v)
//---------------------------------------------------------------------------
`define ANN_LANES 32           // parallel DSP48 multiply-accumulate lanes
`define ANN_SH    11           // hidden = clamp(acc >>> 11, 0, 255)

//---------------------------------------------------------------------------
// Memory files written by train_784.py (out784/). Relative names resolve
// against the simulator / Vivado run directory; use absolute paths with
// forward slashes if Vivado says "cannot open file".
//---------------------------------------------------------------------------
`ifndef SNN_W1_FILE
  `define SNN_W1_FILE      "snn_w1.hex"
`endif
`ifndef SNN_W2_FILE
  `define SNN_W2_FILE      "snn_w2.hex"
`endif
`ifndef SNN_W1_FLAT_FILE
  `define SNN_W1_FLAT_FILE "snn_w1_flat.hex"
`endif
`ifndef SNN_W2_FLAT_FILE
  `define SNN_W2_FLAT_FILE "snn_w2_flat.hex"
`endif
`ifndef SNN_B1_FILE
  `define SNN_B1_FILE      "snn_b1.hex"
`endif
`ifndef SNN_B2_FILE
  `define SNN_B2_FILE      "snn_b2.hex"
`endif
`ifndef ANN_W1_FILE
  `define ANN_W1_FILE      "ann_w1.hex"
`endif
`ifndef ANN_W2_FILE
  `define ANN_W2_FILE      "ann_w2.hex"
`endif
`ifndef ANN_B1_FILE
  `define ANN_B1_FILE      "ann_b1.hex"
`endif
`ifndef ANN_B2_FILE
  `define ANN_B2_FILE      "ann_b2.hex"
`endif
// image preloaded in the UART buffer (press BTNC to classify it; used by the
// power testbench so it does not have to send 784 bytes at 115200 baud)
`ifndef PRELOAD_FILE
  `define PRELOAD_FILE     "preload_image.hex"
`endif

`endif
