//============================================================================
// uart_tx_result.v -- sends the predicted digit back to the PC after every
// image as three bytes: '0'..'9', CR, LF  (8N1). Tera Term shows one digit
// per line; board_test.py reads them to measure the accuracy on the board.
//============================================================================
`timescale 1ns / 1ps
module uart_tx_result #(
    parameter integer CLK_HZ = 100_000_000,
    parameter integer BAUD   = 115200
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       send,        // 1-cycle pulse
    input  wire [3:0] digit,
    output reg        tx = 1'b1
);
    localparam integer DIV = CLK_HZ / BAUD;
    reg [15:0] tick = 16'd0;
    reg [3:0]  bitn = 4'd0;        // 0 start, 1..8 data, 9 stop
    reg [1:0]  nbyte = 2'd0;       // bytes left to send
    reg [9:0]  frame = 10'h3ff;
    reg        active = 1'b0;
    reg [3:0]  d_q = 4'd0;

    wire [7:0] next_byte = (nbyte == 2'd3) ? (8'h30 + {4'd0, d_q}) :
                           (nbyte == 2'd2) ? 8'h0d : 8'h0a;

    always @(posedge clk) begin
        if (rst) begin
            tx <= 1'b1; active <= 1'b0; nbyte <= 2'd0;
        end else if (!active) begin
            if (send) begin d_q <= digit; nbyte <= 2'd3; end
            else if (nbyte != 2'd0) begin
                frame <= {1'b1, next_byte, 1'b0};    // stop, data, start
                active <= 1'b1; tick <= 16'd0; bitn <= 4'd0;
            end
        end else begin
            tx <= frame[bitn];
            if (tick == DIV - 1) begin
                tick <= 16'd0;
                if (bitn == 4'd9) begin active <= 1'b0; nbyte <= nbyte - 2'd1; end
                else bitn <= bitn + 4'd1;
            end else tick <= tick + 16'd1;
        end
    end
endmodule
