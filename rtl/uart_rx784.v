//============================================================================
// uart_rx784.v -- receives one 28x28 image (784 bytes, pixel 0 first) over
//                 the USB-UART (8N1) and stores it as 49 rows of 16 pixels.
//
//  * double buffered: the core reads one bank while the next image arrives
//  * the core reads one 128-bit row per cycle: pix_row -> pix_data (1 cycle)
//  * if the line is idle for 20 ms in the middle of an image, the partial
//    image is thrown away (so a lost byte cannot shift every later image)
//  * bank 1 is preloaded with PRELOAD_FILE, so the board can classify a
//    built-in test image with BTNC before any image is sent
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

module uart_img_rx784 #(
    parameter integer CLK_HZ = 100_000_000,
    parameter integer BAUD   = 115200
) (
    input  wire         clk,
    input  wire         rst,
    input  wire         rx,          // asynchronous serial input
    input  wire [5:0]   pix_row,     // row 0..48 requested by the core
    output reg  [127:0] pix_data,    // that row, one cycle later
    output reg          img_valid    // 1-cycle pulse: a full image has landed
);
    localparam integer DIV  = CLK_HZ / BAUD;
    localparam integer HALF = DIV / 2;

    //------------------------------------------------------------------
    // byte receiver
    //------------------------------------------------------------------
    reg [2:0] rx_s = 3'b111;
    always @(posedge clk) rx_s <= {rx_s[1:0], rx};
    wire rx_sync = rx_s[2];

    localparam R_IDLE = 2'd0, R_START = 2'd1, R_DATA = 2'd2, R_STOP = 2'd3;
    reg [1:0]  rstate = R_IDLE;
    reg [15:0] btick  = 16'd0;
    reg [2:0]  bitno  = 3'd0;
    reg [7:0]  shreg  = 8'd0;
    reg        byte_valid = 1'b0;

    always @(posedge clk) begin
        byte_valid <= 1'b0;
        if (rst) begin
            rstate <= R_IDLE; btick <= 16'd0; bitno <= 3'd0;
        end else begin
            case (rstate)
                R_IDLE:  if (!rx_sync) begin rstate <= R_START; btick <= 16'd0; end
                R_START: if (btick == HALF-1) begin
                             btick <= 16'd0;
                             if (!rx_sync) begin rstate <= R_DATA; bitno <= 3'd0; end
                             else            rstate <= R_IDLE;
                         end else btick <= btick + 16'd1;
                R_DATA:  if (btick == DIV-1) begin
                             btick <= 16'd0;
                             shreg <= {rx_sync, shreg[7:1]};          // LSB first
                             if (bitno == 3'd7) rstate <= R_STOP;
                             else               bitno <= bitno + 3'd1;
                         end else btick <= btick + 16'd1;
                R_STOP:  if (btick == DIV-1) begin
                             btick <= 16'd0; rstate <= R_IDLE; byte_valid <= 1'b1;
                         end else btick <= btick + 16'd1;
            endcase
        end
    end

    //------------------------------------------------------------------
    // image buffer: 2 banks x 64 rows x 128 bit (rows 49..63 unused)
    //------------------------------------------------------------------
    (* ram_style = "block" *) reg [127:0] buf_mem [0:127];
    integer q;
    initial begin
        for (q = 0; q < 128; q = q + 1) buf_mem[q] = 128'd0;
        $readmemh(`PRELOAD_FILE, buf_mem, 64, 64 + `NROW - 1);     // bank 1
    end

    reg [9:0]   wptr  = 10'd0;       // pixel 0..783
    reg         wbank = 1'b0;        // bank being written; core reads ~wbank
    reg [119:0] rowbuf = 120'd0;     // first 15 bytes of the current row

    localparam integer IDLE_CLKS = CLK_HZ / 50;                    // 20 ms
    reg [31:0] idle_cnt = 32'd0;
    always @(posedge clk)
        if (rst || byte_valid || wptr == 10'd0) idle_cnt <= 32'd0;
        else if (idle_cnt != IDLE_CLKS)         idle_cnt <= idle_cnt + 32'd1;
    wire frame_timeout = (idle_cnt == IDLE_CLKS);
    wire [9:0] wp = frame_timeout ? 10'd0 : wptr;

    reg         we = 1'b0;
    reg [6:0]   waddr = 7'd0;
    reg [127:0] wdata = 128'd0;

    always @(posedge clk) begin
        img_valid <= 1'b0;
        we        <= 1'b0;
        if (rst) begin
            wptr <= 10'd0; wbank <= 1'b0;
        end else if (byte_valid) begin
            rowbuf[8*wp[3:0] +: 8] <= shreg;          // byte lands in its lane
            if (wp[3:0] == 4'd15) begin               // row complete
                we    <= 1'b1;
                waddr <= {wbank, wp[9:4]};
                wdata <= {shreg, rowbuf};
            end
            if (wp == `NPIX - 1) begin
                wptr      <= 10'd0;
                wbank     <= ~wbank;                  // hand this bank to the core
                img_valid <= 1'b1;
            end else
                wptr <= wp + 10'd1;
        end else if (frame_timeout) begin
            wptr <= 10'd0;                            // drop the partial image
        end
    end

    // NOTE: img_valid rises one cycle before the last row is written, but the
    // top level starts the core one cycle after img_valid and the core asks
    // for row 0 first, so the last row (48) is always written in time.
    always @(posedge clk) if (we) buf_mem[waddr] <= wdata;
    always @(posedge clk) pix_data <= buf_mem[{~wbank, pix_row}];

endmodule
