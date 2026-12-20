//============================================================================
// tb_core.v -- runs N test images through one core and checks every result
//              against the bit-exact Python model (files from train_784.py).
//
// Defines (iverilog -D..., or Vivado: Simulation settings -> Verilog options):
//   CORE_SNN_FAST / CORE_SNN_BASE / CORE_ANN   which core (default fast SNN)
//   NIMG       number of images (default 1000; use 2 for the baseline core,
//              one image takes 6.5 million cycles there)
//   EXP_FILE   expected digits      (tb_snn_pee.hex, tb_snn_p32.hex, tb_ann_pred.hex)
//   CYC_FILE   expected busy cycles (tb_snn_cyc.hex, ...), optional
//
// Prints: correct vs labels, matches vs Python, average busy cycles/latency.
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

`ifndef CORE_SNN_BASE
  `ifndef CORE_ANN
    `define CORE_SNN_FAST
  `endif
`endif
`ifndef NIMG
  `define NIMG 1000
`endif
`ifndef EXP_FILE
  `ifdef CORE_ANN
    `define EXP_FILE "tb_ann_pred.hex"
  `elsif CORE_SNN_BASE
    `define EXP_FILE "tb_snn_p32.hex"
  `else
    `define EXP_FILE "tb_snn_pee.hex"
  `endif
`endif

module tb_core;
    reg clk = 1'b0, rst = 1'b1, start = 1'b0;
    always #5 clk = ~clk;

    wire busy, done; wire [3:0] digit; wire [5:0] steps_used;
    wire [5:0] pix_row; reg [127:0] pix_data;

`ifdef CORE_SNN_FAST
    snn_core_fast dut (
`elsif CORE_SNN_BASE
    snn_core_base dut (
`else
    ann_core dut (
`endif
        .clk(clk), .rst(rst), .start(start), .busy(busy), .done(done),
        .digit(digit), .steps_used(steps_used), .pix_row(pix_row), .pix_data(pix_data));

    // arrays hold the whole file (1000 images from train_784.py)
    localparam integer NFILE = 1000;
    reg [127:0] img [0:NFILE*`NROW-1];
    reg [7:0]   lab [0:NFILE-1];
    reg [7:0]   exp_d [0:NFILE-1];
    reg [31:0]  exp_c [0:NFILE-1];
    integer     n, cyc, ok_lab, ok_py, ok_cyc, has_cyc, f;
    real        sum_cyc, sum_steps;

    always @(posedge clk) pix_data <= img[n * `NROW + pix_row];
    always @(posedge clk) if (busy) cyc = cyc + 1;

    initial begin
        $readmemh("tb_images.hex", img);
        $readmemh("tb_labels.hex", lab);
        $readmemh(`EXP_FILE, exp_d);
        has_cyc = 0;
`ifdef CYC_FILE
        $readmemh(`CYC_FILE, exp_c); has_cyc = 1;
`endif
`ifdef DUMP_CYC
        f = $fopen("core_cycles.txt", "w");
`endif
        ok_lab = 0; ok_py = 0; ok_cyc = 0; sum_cyc = 0; sum_steps = 0; n = 0;
        repeat (5) @(posedge clk); rst = 1'b0;
        for (n = 0; n < `NIMG; n = n + 1) begin
            cyc = 0;
            @(posedge clk); start = 1'b1;
            @(posedge clk); start = 1'b0;
            @(posedge done); @(negedge clk);
            if (digit == lab[n])   ok_lab = ok_lab + 1;
            if (digit == exp_d[n]) ok_py  = ok_py + 1;
            else $display("  MISMATCH image %0d: core %0d, python %0d", n, digit, exp_d[n]);
            if (has_cyc) begin
                if (cyc == exp_c[n]) ok_cyc = ok_cyc + 1;
                else if (ok_cyc + 5 > n) $display("  cycles image %0d: core %0d, model %0d", n, cyc, exp_c[n]);
            end
`ifdef DUMP_CYC
            $fwrite(f, "%0d %0d %0d\n", cyc, steps_used, digit);
`endif
            sum_cyc = sum_cyc + cyc; sum_steps = sum_steps + steps_used;
            if (n < 3 || (n + 1) % 100 == 0)
                $display("  image %4d: digit %0d (label %0d), steps %0d, busy %0d cycles = %0.2f us",
                         n, digit, lab[n], steps_used, cyc, cyc / 100.0);
        end
        $display("");
        $display("  ===== RESULT (%0d images) =====", `NIMG);
        $display("  correct (vs label)       : %0d  (%0.2f %%)", ok_lab, 100.0 * ok_lab / `NIMG);
        $display("  same as Python model     : %0d of %0d", ok_py, `NIMG);
        if (has_cyc) $display("  cycles equal to model    : %0d of %0d", ok_cyc, `NIMG);
        $display("  average time steps       : %0.2f", sum_steps / `NIMG);
        $display("  average busy cycles      : %0.1f  = %0.3f us at 100 MHz", sum_cyc / `NIMG, sum_cyc / `NIMG / 100.0);
`ifdef DUMP_CYC
        $fclose(f);
`endif
        $finish;
    end
endmodule
