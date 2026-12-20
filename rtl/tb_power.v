//============================================================================
// tb_power.v -- power testbench for top_uart (any core). Uses ONLY the board
// pins, so it also works for the Post-Implementation Functional Simulation,
// whose net names match the routed design that report_power uses.
//
// It presses BTNC, so the core classifies the image that is preloaded in the
// UART buffer (test image 0, a '7'). No serial bytes are needed, so the
// simulation is short. saif_record.tcl records the switching activity only
// while LED[15] (busy) is high.
//============================================================================
`timescale 1ns / 1ps
module tb_power;
    reg clk = 1'b0, rstn = 1'b0, rx = 1'b1, btnc = 1'b0;
    reg [15:0] sw = 16'd0;
    wire [15:0] led; wire [6:0] seg; wire dp; wire [7:0] an; wire txo;
    always #5 clk = ~clk;                                   // 100 MHz

    top_uart dut (
        .CLK100MHZ(clk), .CPU_RESETN(rstn), .UART_TXD_IN(rx), .UART_RXD_OUT(txo),
        .SW(sw), .BTNC(btnc), .LED(led), .SEG(seg), .DP(dp), .AN(an));

    realtime t_start = 0.0, t_end = 0.0;
    reg finished = 1'b0;
    integer p, d;
    always @(posedge led[15]) if (t_start == 0.0) t_start = $realtime;
    always @(negedge led[15]) if (t_start != 0.0 && !finished) begin t_end = $realtime; finished = 1'b1; end

    initial begin
        #200 rstn = 1'b1;
        #800 btnc = 1'b1;                                   // press at 1 us
        #200 btnc = 1'b0;
        wait (finished);
        #100;
        d = 0;
        for (p = 0; p < 10; p = p + 1) if (led[p]) d = p;
        $display("");
        $display("  ===== POWER WINDOW =====");
        $display("  busy started at : %0.3f us", t_start / 1000.0);
        $display("  busy ended at   : %0.3f us", t_end / 1000.0);
        $display("  busy time       : %0.3f us", (t_end - t_start) / 1000.0);
        $display("  predicted digit : %0d (label 7)", d);
        $display("");
        $finish;
    end
endmodule
