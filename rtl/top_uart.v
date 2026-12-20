//============================================================================
// top_uart.v -- Nexys A7 top level for the 784-input cores.
//
// Choose the core with ONE define (Vivado: Settings -> General -> Verilog
// options -> Defines, or synth_design -verilog_define CORE_SNN_FAST):
//     CORE_SNN_FAST   snn_core_fast.v   (the 4 ideas, default)
//     CORE_SNN_BASE   snn_core_base.v   (no ideas, baseline)
//     CORE_ANN        ann_core.v        (ANN with 32 DSP lanes)
//
// HOW TO USE ON THE BOARD
//   Tera Term: Serial, 115200 baud, 8N1, File -> Send file -> *.bin (Binary).
//   Each .bin file is 784 bytes (28x28, row by row, 0..255).
//   After the last byte the core starts by itself.
//   BTNC classifies the last image again; right after programming it
//   classifies the built-in test image (a '7').
//
// DISPLAY / LEDS
//   rightmost 7-seg digit       : predicted digit
//   third + fourth digit (dec.) : number of images received (00..99)
//   The digit is also sent back to the PC as text ('7' + new line), so
//   Tera Term shows it and board_test.py can measure the board accuracy.
//   LED[9:0] one-hot prediction, LED[13] overrun, LED[14] image received,
//   LED[15] busy (the core is working)
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

`ifndef CORE_SNN_BASE
  `ifndef CORE_ANN
    `define CORE_SNN_FAST
  `endif
`endif

module top_uart #(
    parameter integer CLK_HZ = 100_000_000,
    parameter integer BAUD   = 115200
) (
    input  wire        CLK100MHZ,
    input  wire        CPU_RESETN,
    input  wire        UART_TXD_IN,     // serial data FROM the PC
    output wire        UART_RXD_OUT,    // serial data TO the PC (result digit)
    input  wire [15:0] SW,
    input  wire        BTNC,
    output wire [15:0] LED,
    output wire [6:0]  SEG,
    output wire        DP,
    output wire [7:0]  AN
);
    wire clk = CLK100MHZ;

    reg [1:0] rst_sync = 2'b11;
    always @(posedge clk) rst_sync <= {rst_sync[0], ~CPU_RESETN};
    wire rst = rst_sync[1];

    reg [2:0] btn_sync = 3'b000;
    always @(posedge clk) btn_sync <= {btn_sync[1:0], BTNC};
    wire btn_rise = btn_sync[1] & ~btn_sync[2];

    //------------------------------------------------------------------
    // UART receiver (double-buffered, 49 rows x 128 bit per image)
    //------------------------------------------------------------------
    wire [5:0]   pix_row;
    wire [127:0] pix_data;
    wire         img_valid;

    uart_img_rx784 #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_rx (
        .clk(clk), .rst(rst), .rx(UART_TXD_IN),
        .pix_row(pix_row), .pix_data(pix_data), .img_valid(img_valid)
    );

    //------------------------------------------------------------------
    // start control
    //------------------------------------------------------------------
    wire busy, done;
    wire [3:0] digit;
    wire [5:0] steps_used;
    reg  start = 1'b0, pending = 1'b0, got_one = 1'b0, overrun = 1'b0;
    reg  [3:0] cnt_lo = 4'd0, cnt_hi = 4'd0;           // images received (BCD)

    always @(posedge clk) begin
        if (rst) begin
            start <= 1'b0; pending <= 1'b0; got_one <= 1'b0; overrun <= 1'b0;
            cnt_lo <= 4'd0; cnt_hi <= 4'd0;
        end else begin
            start <= 1'b0;
            if (img_valid) begin
                pending <= 1'b1; got_one <= 1'b1;
                if (busy || pending) overrun <= 1'b1;
                if (cnt_lo == 4'd9) begin
                    cnt_lo <= 4'd0; cnt_hi <= (cnt_hi == 4'd9) ? 4'd0 : cnt_hi + 4'd1;
                end else cnt_lo <= cnt_lo + 4'd1;
            end
            if (btn_rise) pending <= 1'b1;               // (re)classify stored image
            if (pending && !busy && !start) begin
                start <= 1'b1; pending <= 1'b0;
            end
        end
    end

    //------------------------------------------------------------------
    // the neural core
    //------------------------------------------------------------------
`ifdef CORE_SNN_FAST
    snn_core_fast u_core (
`elsif CORE_SNN_BASE
    snn_core_base u_core (
`else
    ann_core u_core (
`endif
        .clk(clk), .rst(rst), .start(start), .busy(busy), .done(done),
        .digit(digit), .steps_used(steps_used),
        .pix_row(pix_row), .pix_data(pix_data)
    );

    // send the result back to the PC ('7', CR, LF)
    uart_tx_result #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) u_tx (
        .clk(clk), .rst(rst), .send(done), .digit(digit), .tx(UART_RXD_OUT)
    );

    reg [3:0] digit_q = 4'd0;
    always @(posedge clk)
        if (rst)       digit_q <= 4'd0;
        else if (done) digit_q <= digit;

    //------------------------------------------------------------------
    // display: digit 0 = prediction, digits 2 and 3 = image count
    //------------------------------------------------------------------
    wire [31:0] disp = {16'd0, cnt_hi, cnt_lo, 4'd0, digit_q};
    seg7_x8 u_seg (
        .clk(clk), .rst(rst), .value(disp), .blank(8'b1111_0010),
        .an(AN), .seg(SEG), .dp(DP)
    );

    assign LED = {busy, got_one, overrun, 3'd0, (10'b1 << digit_q)};
endmodule
