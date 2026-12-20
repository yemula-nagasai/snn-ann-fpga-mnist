//============================================================================
// snn_core_fast.v -- 784-256-10 spiking neural network core, NO DSP.
//
// The four ideas (2, 3 and 4 can be switched off in defs784.vh for the
// ablation; idea 1 is the structure of this file):
//   (1) PARALLEL     : one weight-memory row holds the weights from ONE input
//                      to ALL 256 hidden neurons (2048 bit), so one read
//                      updates all 256 membranes in one cycle (256 adders).
//                      The output layer works the same way (10 adders).
//   (2) EVENT-DRIVEN : the spikes of one 16-input row are copied into a small
//                      register and a priority encoder gives one spike per
//                      cycle; rows without spikes are never visited. While the
//                      last spike of a row is sent, the next row is loaded.
//   (3) MEMORY ENABLE: the weight block RAMs are read only for a spike.
//   (4) EARLY EXIT   : after EE_MIN_T steps the core stops as soon as the
//                      best output leads the second best by EE_MARGIN.
//
// SPIKE PIPELINE (one spike per cycle, 5 stages, timing-clean at 100 MHz)
//   A  pick   : priority encoder on the current row -> idxA
//   A2 addr   : idxA -> idxB (drives the block-RAM address only)
//   B  read   : weight row from block RAM
//   B2 reg    : weight row registered in the fabric
//   C  add    : 256 (or 10) membrane adders
//
// SCHEDULE OF ONE TIME STEP
//   ENC  50 cycles : 16 delta-sigma encoders per cycle over 49 rows;
//                    leak + bias of all 256 hidden membranes in cycle 0
//   L1   n_in + 5  : input spikes (1 cycle if none; 788 if EVENT_DRIVEN = 0)
//   FIRE 1         : 256 compares, soft reset, output bias
//   L2   n_hid + 5 : hidden spikes (1 cycle if none; 260 if EVENT_DRIVEN = 0)
//   END  1         : next step, or argmax check (ARG 10 + ADEC 1 cycles)
//
// Interface: pix_row -> pix_data (128 bit = 16 pixels) one cycle later.
//============================================================================
`timescale 1ns / 1ps
`include "defs784.vh"

module snn_core_fast (
    input  wire         clk,
    input  wire         rst,          // synchronous, active high
    input  wire         start,        // 1-cycle pulse
    output reg          busy,
    output reg          done,         // 1-cycle pulse
    output reg  [3:0]   digit,
    output reg  [5:0]   steps_used,   // time steps actually run
    output wire [5:0]   pix_row,
    input  wire [127:0] pix_data
);
    localparam integer NPIX = `NPIX, NHID = `NHID, NOUT = `NOUT, NROW = `NROW;
    localparam integer T = `TSTEPS;

    //------------------------------------------------------------------
    // Memories
    //------------------------------------------------------------------
    (* rom_style = "block" *) reg [NHID*8-1:0] w1_mem [0:NPIX-1];   // 784 x 2048
    (* rom_style = "block" *) reg [NOUT*8-1:0] w2_mem [0:NHID-1];   // 256 x 80
    reg [15:0] b1_rom [0:NHID-1];
    reg [15:0] b2_rom [0:NOUT-1];
    initial begin
        $readmemh(`SNN_W1_FILE, w1_mem);
        $readmemh(`SNN_W2_FILE, w2_mem);
        $readmemh(`SNN_B1_FILE, b1_rom);
        $readmemh(`SNN_B2_FILE, b2_rom);
    end

    (* ram_style = "distributed" *) reg [127:0] eacc_mem [0:63];   // encoder accumulators
    (* ram_style = "distributed" *) reg [15:0]  sp_mem   [0:63];   // input spikes of this step

    wire signed [`VOW-1:0] Vo [0:NOUT-1];     // output membranes (see g_vo)
    wire [NHID-1:0] hfire;                    // hidden membrane >= threshold

    //------------------------------------------------------------------
    // State
    //------------------------------------------------------------------
    localparam S_IDLE = 4'd0, S_ENC = 4'd1, S_L1 = 4'd2, S_FIRE = 4'd3, S_L2 = 4'd4,
               S_END  = 4'd5, S_ARG = 4'd6, S_ADEC = 4'd7, S_DONE = 4'd8;
    reg [3:0]  state;
    reg [5:0]  c;                 // ENC row counter 0..49
    reg [5:0]  t;                 // finished time steps
    reg [NROW-1:0] nz1;           // input rows with spikes, not yet loaded
    reg [NHID-1:0] mask2;         // hidden spikes of this step
    reg [15:0] gmask;             // hidden groups with spikes, not yet loaded
    reg        final_chk;

    // pick stage: current row of spikes
    reg [15:0] crow;              // spikes still to send from the current row
    reg [5:0]  ccur;              // which row (L1: 0..48, L2: group 0..15)
    // pipeline registers
    reg [9:0]  idxA, idxB;
    reg        vA, spA, vA2, spA2, vB, vC;
    reg        vBx;               // vA2 one cycle later, independent of the spike bit
    reg [9:0]  cntA;              // sequential index when EVENT_DRIVEN = 0
    reg [NHID*8-1:0] w1_row, w1_q;
    reg [NOUT*8-1:0] w2_row, w2_q;

    reg [127:0] erow;             // accumulator row read in ENC
    reg [3:0]  k;                 // argmax index
    reg signed [`VOW:0] best, second;
    reg [3:0]  bidx;

    assign pix_row = c;

    localparam signed [`VHW-1:0] VTHR = `VTH;
    localparam signed [`VOW:0]   VMIN = {1'b1, {`VOW{1'b0}}};
    localparam signed [`VOW:0]   MARG = `EE_MARGIN;
    integer n;

    //------------------------------------------------------------------
    // Priority encoders (index of the lowest '1')
    //------------------------------------------------------------------
    function [3:0] lsb16;
        input [15:0] m;
        integer q;
        begin
            lsb16 = 4'd0;
            for (q = 15; q >= 0; q = q - 1) if (m[q]) lsb16 = q;
        end
    endfunction
    function [5:0] lsb64;
        input [63:0] m;
        integer q;
        begin
            lsb64 = 6'd0;
            for (q = 63; q >= 0; q = q - 1) if (m[q]) lsb64 = q;
        end
    endfunction

    wire [3:0]  cbit  = lsb16(crow);                    // next spike in the row
    wire [15:0] crest = crow & (crow - 16'd1);          // row without that spike
    wire [5:0]  nrow1 = lsb64({{(64-NROW){1'b0}}, nz1}); // next input row to load
    wire [3:0]  nrow2 = lsb16(gmask);                   // next hidden group to load
    wire [15:0] hgrp  = mask2[16*nrow2 +: 16];

    // hidden groups that contain spikes (computed from the fire decisions)
    wire [15:0] hnz;
    genvar gg;
    generate for (gg = 0; gg < 16; gg = gg + 1) begin : g_hnz
        assign hnz[gg] = |hfire[16*gg +: 16];
    end endgenerate

    //------------------------------------------------------------------
    // Encoder row (16 pixels) for ENC
    //------------------------------------------------------------------
    wire [127:0] eold = (t == 6'd0) ? 128'd0 : erow;
    reg  [127:0] enew;
    reg  [15:0]  espk;
    integer b;
    always @(*) begin
        for (b = 0; b < 16; b = b + 1) begin
            {espk[b], enew[8*b +: 8]} = {1'b0, eold[8*b +: 8]} + {1'b0, pix_data[8*b +: 8]};
        end
    end
    always @(posedge clk) erow <= eacc_mem[c];

    always @(posedge clk)
        if (state == S_ENC && c != 6'd0) begin
            sp_mem[c - 6'd1]   <= espk;
            eacc_mem[c - 6'd1] <= enew;
        end

    wire seq_l1_sp = sp_mem[cntA[9:4]][cntA[3:0]];     // EVENT_DRIVEN = 0

    //------------------------------------------------------------------
    // Weight reads (idea 3: only for a spike when MEM_ENABLE = 1)
    //------------------------------------------------------------------
    wire rd_en = (`MEM_ENABLE) ? (vA2 & spA2) : 1'b1;
    wire q_en  = (`MEM_ENABLE) ? vB : 1'b1;
    always @(posedge clk) if (rd_en && state == S_L1) w1_row <= w1_mem[idxB];
    always @(posedge clk) if (rd_en && state == S_L2) w2_row <= w2_mem[idxB[7:0]];
    always @(posedge clk) if (q_en && state == S_L1) w1_q <= w1_row;
    always @(posedge clk) if (q_en && state == S_L2) w2_q <= w2_row;

    //------------------------------------------------------------------
    // Membranes: one register + one adder per neuron (idea 1)
    //------------------------------------------------------------------
    wire m_clear = (state == S_IDLE) && start;
    wire m_leak  = (state == S_ENC) && (c == 6'd0);     // leak + bias, once per step
    wire m_add1  = vC && (state == S_L1);               // + one W1 row
    wire m_fire  = (state == S_FIRE);                   // soft reset / output bias
    wire m_add2  = vC && (state == S_L2);               // + one W2 row

    genvar gn;
    generate for (gn = 0; gn < NHID; gn = gn + 1) begin : g_vh
        reg signed [`VHW-1:0] vh;
        assign hfire[gn] = (vh >= VTHR);
        always @(posedge clk)
            if (m_clear)     vh <= {`VHW{1'b0}};
            else if (m_leak) vh <= vh - (vh >>> 3) + $signed({{(`VHW-16){b1_rom[gn][15]}}, b1_rom[gn]});
            else if (m_add1) vh <= vh + $signed({{(`VHW-8){w1_q[8*gn+7]}}, w1_q[8*gn +: 8]});
            else if (m_fire && hfire[gn]) vh <= vh - VTHR;
    end endgenerate

    generate for (gn = 0; gn < NOUT; gn = gn + 1) begin : g_vo
        reg signed [`VOW-1:0] vo;
        assign Vo[gn] = vo;
        always @(posedge clk)
            if (m_clear)     vo <= {`VOW{1'b0}};
            else if (m_fire) vo <= vo + $signed({{(`VOW-16){b2_rom[gn][15]}}, b2_rom[gn]});
            else if (m_add2) vo <= vo + $signed({{(`VOW-8){w2_q[8*gn+7]}}, w2_q[8*gn +: 8]});
    end endgenerate

    //------------------------------------------------------------------
    // Main FSM
    //------------------------------------------------------------------
    // nothing left in stages A, A2, B (the last add, stage C, runs in this cycle)
    wire pipe_empty = !vA && !vA2 && !vBx;

    always @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state <= S_IDLE; busy <= 1'b0; digit <= 4'd0; steps_used <= 6'd0;
            c <= 6'd0; t <= 6'd0; nz1 <= {NROW{1'b0}}; mask2 <= {NHID{1'b0}}; gmask <= 16'd0;
            crow <= 16'd0; ccur <= 6'd0; cntA <= 10'd0;
            vA <= 1'b0; spA <= 1'b0; vA2 <= 1'b0; spA2 <= 1'b0; vB <= 1'b0; vBx <= 1'b0; vC <= 1'b0;
        end else begin
            // pipeline A2 -> B -> B2/C (shared by L1 and L2)
            idxB <= idxA; vA2 <= vA; spA2 <= spA;
            vB <= vA2 & spA2; vBx <= vA2;
            vC <= vB;

            case (state)
            S_IDLE: if (start) begin
                busy <= 1'b1; t <= 6'd0; c <= 6'd0;
                state <= S_ENC;
            end

            //---------------- encode 49 rows, leak + bias ------------------
            S_ENC: begin
                if (c != 6'd0) nz1[c - 6'd1] <= |espk;
                if (c == NROW) begin
                    state <= S_L1; c <= 6'd0; crow <= 16'd0; cntA <= 10'd0;
                    vA <= 1'b0;
                end else
                    c <= c + 6'd1;
            end

            //---------------- input spikes -> hidden membranes -------------
            S_L1: begin
                if (`EVENT_DRIVEN) begin
                    if (crow != 16'd0) begin
                        idxA <= {ccur, cbit}; vA <= 1'b1; spA <= 1'b1;
                    end else vA <= 1'b0;
                    if (crest == 16'd0) begin              // row used up: load the next one
                        if (nz1 != {NROW{1'b0}}) begin
                            ccur <= nrow1; crow <= sp_mem[nrow1]; nz1[nrow1] <= 1'b0;
                        end else crow <= 16'd0;
                    end else crow <= crest;
                    if (nz1 == {NROW{1'b0}} && crow == 16'd0 && pipe_empty) state <= S_FIRE;
                end else begin
                    if (cntA != NPIX) begin
                        idxA <= cntA; vA <= 1'b1; spA <= seq_l1_sp; cntA <= cntA + 10'd1;
                    end else vA <= 1'b0;
                    if (cntA == NPIX && pipe_empty) state <= S_FIRE;
                end
            end

            //---------------- hidden fire, output bias ----------------------
            S_FIRE: begin
                mask2 <= hfire; gmask <= hnz;
                crow <= 16'd0; cntA <= 10'd0; vA <= 1'b0;
                state <= S_L2;
            end

            //---------------- hidden spikes -> output membranes -------------
            S_L2: begin
                if (`EVENT_DRIVEN) begin
                    if (crow != 16'd0) begin
                        idxA <= {2'b00, ccur[3:0], cbit}; vA <= 1'b1; spA <= 1'b1;
                    end else vA <= 1'b0;
                    if (crest == 16'd0) begin
                        if (gmask != 16'd0) begin
                            ccur <= {2'b00, nrow2}; crow <= hgrp; gmask[nrow2] <= 1'b0;
                        end else crow <= 16'd0;
                    end else crow <= crest;
                    if (gmask == 16'd0 && crow == 16'd0 && pipe_empty) state <= S_END;
                end else begin
                    if (cntA != NHID) begin
                        idxA <= cntA; vA <= 1'b1; spA <= mask2[cntA[7:0]]; cntA <= cntA + 10'd1;
                    end else vA <= 1'b0;
                    if (cntA == NHID && pipe_empty) state <= S_END;
                end
            end

            //---------------- end of step: continue, check or finish -------
            S_END: begin
                t <= t + 6'd1; c <= 6'd0;
                if (t + 6'd1 == T) begin
                    final_chk <= 1'b1; state <= S_ARG; k <= 4'd0; best <= VMIN; second <= VMIN;
                end else if ((`EARLY_EXIT) && (t + 6'd1 >= `EE_MIN_T)) begin
                    final_chk <= 1'b0; state <= S_ARG; k <= 4'd0; best <= VMIN; second <= VMIN;
                end else
                    state <= S_ENC;
            end

            S_ARG: begin                                    // 10 cycles
                if ($signed({Vo[k][`VOW-1], Vo[k]}) > best) begin
                    second <= best; best <= {Vo[k][`VOW-1], Vo[k]}; bidx <= k;
                end else if ($signed({Vo[k][`VOW-1], Vo[k]}) > second)
                    second <= {Vo[k][`VOW-1], Vo[k]};
                if (k == NOUT - 1) state <= S_ADEC;
                k <= k + 4'd1;
            end

            S_ADEC: begin
                if (final_chk || (best - second >= MARG)) begin
                    digit <= bidx; steps_used <= t; state <= S_DONE;
                end else
                    state <= S_ENC;
            end

            S_DONE: begin
                busy <= 1'b0; done <= 1'b1; state <= S_IDLE;
            end
            default: state <= S_IDLE;
            endcase
        end
    end
endmodule
