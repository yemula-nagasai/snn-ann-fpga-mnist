//============================================================================
// seg7_x8.v -- 8-digit multiplexed seven-segment driver (Nexys A7 / Basys 3).
//
// The board wires all eight digits' cathodes together and switches the common
// ANODE of one digit at a time. We must therefore scan: light digit 0, then 1,
// ... fast enough (>~60 Hz full scan) that persistence of vision fuses them.
//
// Here: cnt[18:16] selects the digit, so each digit is on for 65536 clocks
// = 0.66 ms  ->  1.5 kHz per digit, 190 Hz full scan. No flicker.
//
// Both an and seg are ACTIVE LOW on this board.
// seg bit order is {g,f,e,d,c,b,a}, i.e. seg[0] = segment A.
//============================================================================
`timescale 1ns / 1ps
module seg7_x8 (
    input  wire        clk,
    input  wire        rst,
    input  wire [31:0] value,   // eight hex nibbles, value[3:0] = rightmost
    input  wire [7:0]  blank,   // 1 = blank that digit
    output reg  [7:0]  an,
    output reg  [6:0]  seg,
    output wire        dp
);
    assign dp = 1'b1;           // decimal points off

    reg [18:0] cnt;
    always @(posedge clk)
        if (rst) cnt <= 19'd0;
        else     cnt <= cnt + 19'd1;

    wire [2:0] sel = cnt[18:16];

    reg [3:0] nib;
    always @(*) begin
        case (sel)
            3'd0: nib = value[3:0];
            3'd1: nib = value[7:4];
            3'd2: nib = value[11:8];
            3'd3: nib = value[15:12];
            3'd4: nib = value[19:16];
            3'd5: nib = value[23:20];
            3'd6: nib = value[27:24];
            default: nib = value[31:28];
        endcase
    end

    // hex -> seven segment, active low
    always @(*) begin
        case (nib)
            4'h0: seg = 7'b1000000;
            4'h1: seg = 7'b1111001;
            4'h2: seg = 7'b0100100;
            4'h3: seg = 7'b0110000;
            4'h4: seg = 7'b0011001;
            4'h5: seg = 7'b0010010;
            4'h6: seg = 7'b0000010;
            4'h7: seg = 7'b1111000;
            4'h8: seg = 7'b0000000;
            4'h9: seg = 7'b0010000;
            4'hA: seg = 7'b0001000;
            4'hB: seg = 7'b0000011;
            4'hC: seg = 7'b1000110;
            4'hD: seg = 7'b0100001;
            4'hE: seg = 7'b0000110;
            default: seg = 7'b0001110;   // F
        endcase
    end

    always @(*) begin
        if (blank[sel]) an = 8'hFF;              // all off
        else            an = ~(8'b0000_0001 << sel);
    end

endmodule