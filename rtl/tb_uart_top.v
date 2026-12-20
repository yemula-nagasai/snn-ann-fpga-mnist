//============================================================================
// tb_uart_top.v -- board-level test of top_uart: sends test images over the
// serial line, checks the one-hot LEDs, the result sent back on UART_RXD_OUT
// and the BTNC re-run of the built-in (preloaded) image.
// A fast baud rate (1 Mbaud) is used only to keep the simulation short; the
// board uses 115200 (default parameter of top_uart).
// Defines: CORE_SNN_FAST / CORE_SNN_BASE / CORE_ANN, NSEND (default 3),
//          EXP_FILE (expected digits, as in tb_core.v)
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"
`ifndef NSEND
  `define NSEND 3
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

module tb_uart_top;
    localparam integer BAUD = 1_000_000, BIT_NS = 1000;
    reg clk = 1'b0, rstn = 1'b0, rx = 1'b1, btnc = 1'b0;
    reg [15:0] sw = 16'd0;
    wire [15:0] led; wire [6:0] seg; wire dp; wire [7:0] an; wire txo;
    always #5 clk = ~clk;

    top_uart #(.BAUD(BAUD)) dut (
        .CLK100MHZ(clk), .CPU_RESETN(rstn), .UART_TXD_IN(rx), .UART_RXD_OUT(txo),
        .SW(sw), .BTNC(btnc), .LED(led), .SEG(seg), .DP(dp), .AN(an));

    localparam integer NFILE = 1000;
    reg [127:0] img [0:NFILE*`NROW-1];
    reg [7:0]   exp_d [0:NFILE-1];
    integer n, p, b, errors, d;

    task send_byte(input [7:0] v);
        begin
            rx = 1'b0; #(BIT_NS);
            for (b = 0; b < 8; b = b + 1) begin rx = v[b]; #(BIT_NS); end
            rx = 1'b1; #(BIT_NS);
        end
    endtask

    // receive the result text from the board ('d', CR, LF)
    reg [7:0] rbyte; integer rb; reg [7:0] last_char = 8'd0; integer nchars = 0;
    always @(negedge txo) begin
        #(BIT_NS + BIT_NS / 2);
        for (rb = 0; rb < 8; rb = rb + 1) begin rbyte[rb] = txo; #(BIT_NS); end
        if (rbyte >= 8'h30 && rbyte <= 8'h39) begin last_char = rbyte; nchars = nchars + 1; end
    end

    function integer onehot(input [9:0] v);
        integer q; begin onehot = -1; for (q = 0; q < 10; q = q + 1) if (v[q]) onehot = q; end
    endfunction

    initial begin
        $readmemh("tb_images.hex", img);
        $readmemh(`EXP_FILE, exp_d);
        errors = 0;
        #200 rstn = 1'b1; #1000;

        // 1) BTNC: classify the preloaded image (= test image 0)
        btnc = 1'b1; #100; btnc = 1'b0;
        wait (led[15]); wait (!led[15]); #(40 * BIT_NS);
        d = onehot(led[9:0]);
        $display("  BTNC  preloaded image : LED digit %0d, UART '%c', expected %0d", d, last_char, exp_d[0]);
        if (d != exp_d[0] || last_char != 8'h30 + exp_d[0]) errors = errors + 1;

        // 2) send images over the serial line
        for (n = 0; n < `NSEND; n = n + 1) begin
            for (p = 0; p < `NPIX; p = p + 1)
                send_byte(img[n * `NROW + p / 16][8 * (p % 16) +: 8]);
            wait (led[15]); wait (!led[15]); #(40 * BIT_NS);
            d = onehot(led[9:0]);
            $display("  image %0d sent         : LED digit %0d, UART '%c', expected %0d, count %0d%0d",
                     n, d, last_char, exp_d[n], dut.cnt_hi, dut.cnt_lo);
            if (d != exp_d[n] || last_char != 8'h30 + exp_d[n]) errors = errors + 1;
        end
        if (dut.overrun) begin $display("  overrun LED is on!"); errors = errors + 1; end
        $display("");
        $display("  UART TOP TEST: %0s (%0d errors, %0d result characters received)",
                 errors == 0 ? "PASS" : "FAIL", errors, nchars);
        $finish;
    end
endmodule
