//============================================================================
// ann_core.v -- 784-256-10 ANN (ReLU) with 32 parallel DSP48 MAC lanes.
//
//   hidden[j] = clamp( (b1[j] + sum_i W1[i][j] * pixel[i]) >>> 11 , 0, 255 )
//   out[k]    =         b2[k] + sum_j W2[j][k] * hidden[j]
//   digit     = argmax(out)
// W1, W2 are int8, pixels and hidden values are uint8, biases int32.
//
// SCHEDULE
//   Layer 1: 8 groups of 32 hidden neurons; each group reads one 256-bit
//            weight row (32 weights) and one pixel per cycle, so the 32
//            lanes work in parallel: 784 + 4 cycles per group.
//   Layer 2: lanes 0..9 compute the 10 outputs: 256 + 4 cycles.
//   ARG 10 + ADEC 1 cycles. Total 6,576 busy cycles (65.8 us at 100 MHz).
// Each lane is A-reg -> multiplier (M-reg) -> accumulator (P-reg), which
// maps to one DSP48E1.
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

(* use_dsp = "yes" *)
module mac_lane (
    input  wire               clk,
    input  wire               load,      // acc <= init
    input  wire signed [31:0] init,
    input  wire               acc_en,    // acc <= acc + prod
    input  wire signed [7:0]  a,         // weight
    input  wire        [7:0]  x,         // pixel or hidden value (unsigned)
    output reg  signed [31:0] acc
);
    reg signed [7:0]  a_r;
    reg signed [8:0]  x_r;
    reg signed [16:0] prod;
    always @(posedge clk) begin
        a_r  <= a;
        x_r  <= {1'b0, x};
        prod <= a_r * x_r;
        if (load)        acc <= init;
        else if (acc_en) acc <= acc + prod;
    end
endmodule

module ann_core (
    input  wire         clk,
    input  wire         rst,
    input  wire         start,
    output reg          busy,
    output reg          done,
    output reg  [3:0]   digit,
    output reg  [5:0]   steps_used,      // always 1 (kept for the same top)
    output wire [5:0]   pix_row,
    input  wire [127:0] pix_data
);
    localparam integer NPIX = `NPIX, NHID = `NHID, NOUT = `NOUT, L = `ANN_LANES;
    localparam integer G = NHID / L;                       // 8 groups

    (* rom_style = "block" *) reg [L*8-1:0]    w1_mem [0:G*NPIX-1];   // 6272 x 256
    (* rom_style = "block" *) reg [NOUT*8-1:0] w2_mem [0:NHID-1];     // 256 x 80
    reg [31:0] b1_rom [0:NHID-1];
    reg [31:0] b2_rom [0:NOUT-1];
    initial begin
        $readmemh(`ANN_W1_FILE, w1_mem);
        $readmemh(`ANN_W2_FILE, w2_mem);
        $readmemh(`ANN_B1_FILE, b1_rom);
        $readmemh(`ANN_B2_FILE, b2_rom);
    end

    wire [7:0] h [0:NHID-1];                               // hidden values (g_h)

    localparam S_IDLE = 3'd0, S_L1 = 3'd1, S_L2 = 3'd2, S_ARG = 3'd3,
               S_ADEC = 3'd4, S_DONE = 3'd5;
    reg [2:0]  state;
    reg [9:0]  i, i_d;            // cycle counter inside a group / layer 2
    reg [3:0]  g;                 // hidden group 0..7
    reg [12:0] wa;                // w1 address = g*784 + i
    reg        v0, v1, v2, v3;    // issue -> data -> product -> accumulate
    reg [3:0]  k;
    reg signed [32:0] best;
    reg [3:0]  bidx;

    assign pix_row = i[9:4];

    // memory reads
    reg [L*8-1:0]    w1_row;
    reg [NOUT*8-1:0] w2_row;
    reg [7:0]        h_d;
    always @(posedge clk) begin
        if (state == S_L1) w1_row <= w1_mem[wa];
        if (state == S_L2) w2_row <= w2_mem[i[7:0]];
        h_d <= h[i[7:0]];
    end

    // lane inputs
    wire [7:0] xin = (state == S_L1) ? pix_data[8*i_d[3:0] +: 8] : h_d;
    wire        lane_load;
    wire [31:0] acc [0:L-1];
    reg         load_r;
    integer n;

    genvar l;
    generate for (l = 0; l < L; l = l + 1) begin : g_lane
        wire [7:0]  a_l  = (state == S_L1) ? w1_row[8*l +: 8]
                         : (l < NOUT ? w2_row[8*(l % NOUT) +: 8] : 8'd0);
        wire [31:0] init = (state == S_L2 || (state == S_L1 && i == NPIX + 3 && g == G - 1))
                         ? ((l < NOUT) ? b2_rom[l % NOUT] : 32'd0)
                         : (state == S_L1 && i == NPIX + 3) ? b1_rom[((g + 4'd1) % G) * L + l]
                         : b1_rom[l];
        mac_lane u_mac (.clk(clk), .load(load_r), .init(init), .acc_en(v3),
                        .a(a_l), .x(xin), .acc(acc[l]));
    end endgenerate

    // hidden value: clamp(acc >>> SH, 0, 255)
    function [7:0] relu8;
        input signed [31:0] a;
        reg signed [31:0] s;
        begin
            s = a >>> `ANN_SH;
            relu8 = (s < 0) ? 8'd0 : (s > 255) ? 8'd255 : s[7:0];
        end
    endfunction

    always @(*) load_r = (state == S_IDLE && start) ||
                         (state == S_L1 && i == NPIX + 3);

    // hidden registers: written 32 at a time at the end of each group
    wire h_store = (state == S_L1) && (i == NPIX + 3);
    genvar gh;
    generate for (gh = 0; gh < NHID; gh = gh + 1) begin : g_h
        reg [7:0] hv;
        assign h[gh] = hv;
        always @(posedge clk) if (h_store && g == gh / L) hv <= relu8(acc[gh % L]);
    end endgenerate

    always @(posedge clk) begin
        done <= 1'b0;
        v1 <= v0; v2 <= v1; v3 <= v2; i_d <= i;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; digit <= 4'd0; steps_used <= 6'd0;
            i <= 10'd0; g <= 4'd0; wa <= 13'd0; v0 <= 1'b0; v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0;
        end else begin
            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; i <= 10'd0; g <= 4'd0; wa <= 13'd0; v0 <= 1'b1;
                state <= S_L1;
            end

            S_L1: begin                                 // 788 cycles per group
                if (i < NPIX - 1) begin
                    i <= i + 10'd1; wa <= wa + 13'd1; v0 <= 1'b1;
                end else if (i < NPIX + 3) begin
                    i <= i + 10'd1; v0 <= 1'b0;
                    if (i == NPIX - 1) wa <= wa + 13'd1;
                end else begin                          // i == 787: store hidden values
                    i <= 10'd0;
                    if (g == G - 1) begin state <= S_L2; v0 <= 1'b1; end
                    else begin g <= g + 4'd1; v0 <= 1'b1; end
                end
            end

            S_L2: begin                                 // 260 cycles
                if (i < NHID - 1) begin i <= i + 10'd1; v0 <= 1'b1; end
                else if (i < NHID + 3) begin i <= i + 10'd1; v0 <= 1'b0; end
                else begin state <= S_ARG; k <= 4'd0; best <= {1'b1, 32'd0}; end
            end

            S_ARG: begin
                if ($signed({acc[k][31], acc[k]}) > best) begin
                    best <= {acc[k][31], acc[k]}; bidx <= k;
                end
                if (k == NOUT - 1) state <= S_ADEC;
                k <= k + 4'd1;
            end

            S_ADEC: begin digit <= bidx; steps_used <= 6'd1; state <= S_DONE; end
            S_DONE: begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
