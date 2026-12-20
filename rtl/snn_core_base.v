//============================================================================
// snn_core_base.v -- 784-256-10 SNN WITHOUT the four ideas (the baseline).
//
// Same maths as snn_core_fast.v at 32 time steps (bit-exact, same weights),
// but built the simple way:
//   * one encoder, one adder: every pixel, every synapse is visited one after
//     the other (no parallel neurons)
//   * every synapse is visited even when its input spike is 0 (no event-driven)
//   * the weight memory is read in every cycle (no memory enable)
//   * always 32 time steps (no early exit)
// Membranes are kept in a small RAM, weights in one 8-bit wide block RAM.
//
// SCHEDULE OF ONE TIME STEP
//   ENC  785 cycles      : one pixel per cycle
//   L1   256 x 786       : for each hidden neuron: 784 synapses + fire
//   L2   10 x 258        : for each output neuron: 256 synapses
//   END  1
// Last step: ARG 10 + ADEC 1. Total 6,546,636 busy cycles (about 65.5 ms).
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

module snn_core_base (
    input  wire         clk,
    input  wire         rst,
    input  wire         start,
    output reg          busy,
    output reg          done,
    output reg  [3:0]   digit,
    output reg  [5:0]   steps_used,
    output wire [5:0]   pix_row,
    input  wire [127:0] pix_data
);
    localparam integer NPIX = `NPIX, NHID = `NHID, NOUT = `NOUT;
    localparam integer T = `TSTEPS;

    (* rom_style = "block" *) reg [7:0] w1_mem [0:NPIX*NHID-1];   // addr = i*256 + j
    (* rom_style = "block" *) reg [7:0] w2_mem [0:NHID*NOUT-1];   // addr = j*10 + k
    reg [15:0] b1_rom [0:NHID-1];
    reg [15:0] b2_rom [0:NOUT-1];
    initial begin
        $readmemh(`SNN_W1_FLAT_FILE, w1_mem);
        $readmemh(`SNN_W2_FLAT_FILE, w2_mem);
        $readmemh(`SNN_B1_FILE, b1_rom);
        $readmemh(`SNN_B2_FILE, b2_rom);
    end

    (* ram_style = "block" *)       reg [`VHW-1:0] vh_mem   [0:NHID-1];
    (* ram_style = "block" *)       reg [7:0]      eacc_mem [0:1023];
    (* ram_style = "distributed" *) reg            sp_mem   [0:1023];
    (* ram_style = "distributed" *) reg            h_mem    [0:NHID-1];
    wire signed [`VOW-1:0] Vo [0:NOUT-1];

    localparam S_IDLE = 3'd0, S_ENC = 3'd1, S_L1 = 3'd2, S_L2 = 3'd3,
               S_END  = 3'd4, S_ARG = 3'd5, S_ADEC = 3'd6, S_DONE = 3'd7;
    reg [2:0]  state;
    reg [5:0]  t;
    reg [9:0]  p, p_d;            // pixel counter in ENC
    reg [9:0]  i;                 // synapse counter (0..785) in L1
    reg [8:0]  j;                 // hidden neuron
    reg [8:0]  jj;                // synapse counter (0..257) in L2
    reg [3:0]  k;                 // output neuron
    reg [11:0] a2;                // w2 address = jj*10 + k

    reg [7:0]  erow8;
    reg [7:0]  w_q;   reg s_q;
    reg [`VHW-1:0] vh_q;
    reg signed [`VHW-1:0] acc1;
    reg signed [`VOW-1:0] acc2;
    reg signed [`VOW:0] best, second;
    reg [3:0]  bidx;

    assign pix_row = p[9:4];

    integer n;
    localparam signed [`VHW-1:0] VTHR = `VTH;
    localparam signed [`VOW:0]   VMIN = {1'b1, {`VOW{1'b0}}};

    // encoder (one pixel)
    wire [7:0] pbyte = pix_data[8*p_d[3:0] +: 8];
    wire [8:0] esum  = {1'b0, (t == 6'd0) ? 8'd0 : erow8} + {1'b0, pbyte};

    // memory reads (always enabled: no memory-enable idea here)
    always @(posedge clk) begin
        erow8 <= eacc_mem[p];
        w_q   <= w1_mem[{i, j[7:0]}];
        s_q   <= sp_mem[i];
        vh_q  <= vh_mem[j[7:0]];
    end
    reg [7:0] w2_q; reg h_q;
    always @(posedge clk) begin
        w2_q <= w2_mem[a2];
        h_q  <= h_mem[jj[7:0]];
    end

    wire signed [`VHW-1:0] vh_old  = (t == 6'd0) ? {`VHW{1'b0}} : $signed(vh_q);
    wire signed [`VHW-1:0] vh_leak = vh_old - (vh_old >>> 3) + $signed({{(`VHW-16){b1_rom[j[7:0]][15]}}, b1_rom[j[7:0]]});
    wire signed [`VHW-1:0] w_ext   = $signed({{(`VHW-8){w_q[7]}}, w_q});
    wire signed [`VOW-1:0] w2_ext  = $signed({{(`VOW-8){w2_q[7]}}, w2_q});
    wire signed [`VOW-1:0] b2_ext  = $signed({{(`VOW-16){b2_rom[k][15]}}, b2_rom[k]});

    wire vo_clear = (state == S_IDLE) && start;
    wire vo_write = (state == S_L2) && (jj == NHID + 1);
    genvar gk;
    generate for (gk = 0; gk < NOUT; gk = gk + 1) begin : g_vo
        reg signed [`VOW-1:0] vo;
        assign Vo[gk] = vo;
        always @(posedge clk)
            if (vo_clear) vo <= {`VOW{1'b0}};
            else if (vo_write && k == gk) vo <= acc2;
    end endgenerate

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; digit <= 4'd0; steps_used <= 6'd0;
            p <= 10'd0; i <= 10'd0; j <= 9'd0; jj <= 9'd0; k <= 4'd0; t <= 6'd0; a2 <= 12'd0;
        end else begin
            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; t <= 6'd0; p <= 10'd0;
                k <= 4'd0;
                state <= S_ENC;
            end

            S_ENC: begin                                     // 785 cycles
                p_d <= p;
                if (p != 10'd0) begin
                    eacc_mem[p_d] <= esum[7:0];
                    sp_mem[p_d]   <= esum[8];
                end
                if (p == NPIX) begin
                    state <= S_L1; p <= 10'd0; i <= 10'd0; j <= 9'd0;
                end else p <= p + 10'd1;
            end

            S_L1: begin                                      // 786 cycles per neuron
                if (i == 10'd1)
                    acc1 <= vh_leak + (s_q ? w_ext : {`VHW{1'b0}});
                else if (i >= 10'd2 && i <= NPIX)
                    acc1 <= acc1 + (s_q ? w_ext : {`VHW{1'b0}});
                if (i == NPIX + 1) begin
                    if (acc1 >= VTHR) begin vh_mem[j[7:0]] <= acc1 - VTHR; h_mem[j[7:0]] <= 1'b1; end
                    else              begin vh_mem[j[7:0]] <= acc1;        h_mem[j[7:0]] <= 1'b0; end
                    i <= 10'd0;
                    if (j == NHID - 1) begin
                        state <= S_L2; k <= 4'd0; jj <= 9'd0; a2 <= 12'd0;
                    end else j <= j + 9'd1;
                end else i <= i + 10'd1;
            end

            S_L2: begin                                      // 258 cycles per output
                if (jj == 9'd1)
                    acc2 <= Vo[k] + b2_ext + (h_q ? w2_ext : {`VOW{1'b0}});
                else if (jj >= 9'd2 && jj <= NHID)
                    acc2 <= acc2 + (h_q ? w2_ext : {`VOW{1'b0}});
                if (jj == NHID + 1) begin
                    jj <= 9'd0; a2 <= {8'd0, k} + 12'd1;
                    if (k == NOUT - 1) state <= S_END;
                    else k <= k + 4'd1;
                end else begin
                    jj <= jj + 9'd1;
                    a2 <= a2 + 12'd10;
                end
            end

            S_END: begin
                t <= t + 6'd1; p <= 10'd0;
                if (t + 6'd1 == T) begin
                    state <= S_ARG; k <= 4'd0; best <= VMIN; second <= VMIN;
                end else state <= S_ENC;
            end

            S_ARG: begin
                if ($signed({Vo[k][`VOW-1], Vo[k]}) > best) begin
                    second <= best; best <= {Vo[k][`VOW-1], Vo[k]}; bidx <= k;
                end else if ($signed({Vo[k][`VOW-1], Vo[k]}) > second)
                    second <= {Vo[k][`VOW-1], Vo[k]};
                if (k == NOUT - 1) state <= S_ADEC;
                k <= k + 4'd1;
            end

            S_ADEC: begin digit <= bidx; steps_used <= t; state <= S_DONE; end
            S_DONE: begin busy <= 1'b0; done <= 1'b1; state <= S_IDLE; end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
