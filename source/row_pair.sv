// One row-pair of a direction array: K DSP lanes (two rows packed per lane), J LUT columns (two LUT
// multipliers each, entering DSP lanes 0..J-1 through C), per-lane unpack and alignment, a two-stage
// reduction whose second stage also adds the bias and the projection halves (the pre-activation).
// Timing from the registered schedule word (cycle c): DSP A/B c+1, M c+2, P c+3, stage 1 c+4,
// pre/res c+5. Alignment shifts are left shifts (the format guarantees it), applied per lane, exact.
// No reset in the data path; weights are a compact distributed ROM (2*WB bits per lane).
module row_pair #(
    parameter int K = 11,
    parameter int J = 0,
    parameter int WB = 6,
    parameter int NSLOT = 128,
    parameter int S = 4,
    parameter int L = 4,
    parameter int ROWS = 328,
    parameter int ROW0 = 0,
    parameter int XF = 13,
    parameter int PF = 14,
    parameter string ROM_FILE = "",
    parameter string BIAS_FILE = ""
) (
    input  logic clk,
    input  c2_pkg::sched_t ins,                              // registered schedule word (array)
    input  logic [c2_pkg::OPW-1:0] opnd [K + J],
    input  logic signed [c2_pkg::XW-1:0] x_opnd,
    input  c2_pkg::tag_t tp,                                 // tag aligned with P (c+3)
    input  c2_pkg::tag_t t1,                                 // tag aligned with stage 1 (c+4)
    input  c2_pkg::tag_t t2,                                 // tag aligned with pre/res (c+5)
    output logic signed [c2_pkg::PREW-1:0] pre0, pre1,       // HID: pre-activations (Q.PF)
    output logic signed [c2_pkg::PREW-1:0] res0, res1        // PROJ/ATTE/ATTQ/X: aligned row results
);
    import c2_pkg::*;
    localparam int CPC = K + J;
    localparam int FIELD = AW - WB;
    localparam int LW = 2 * WB;
    localparam int ROMW = K * LW + 2 * J * WB;
    localparam int SW = FIELD + 19;
    localparam int RW = PREW;
    localparam int TB = (S > 1) ? $clog2(S) : 1;
    localparam int PA = TB + 2;

    // ------------------------------------------------------------------ weight ROM
    (* rom_style = "distributed" *) logic [ROMW-1:0] rom [0:NSLOT-1];
    initial if (ROM_FILE != "") $readmemh(ROM_FILE, rom);
    wire [ROMW-1:0] romw = rom[ins.rom];
    wire isx = ins.valid && ins.op == OP_X;

    // ------------------------------------------------------------------ LUT columns -> C words
    logic signed [PW-1:0] cword [K];
    for (genvar j = 0; j < K; j++) begin : cw
        if (j < J) begin : lut
            wire signed [WB-1:0] w0 = romw[(2*(J-1-j))*WB +: WB];
            wire signed [WB-1:0] w1 = romw[(2*(J-1-j)+1)*WB +: WB];
            wire signed [OPW-1:0] a = opnd[K + j];
            (* use_dsp = "no" *) logic signed [WB+OPW-1:0] p0, p1;
            always_ff @(posedge clk) begin p0 <= w0 * a; p1 <= w1 * a; end
            assign cword[j] = (PW'(p1) <<< FIELD) + PW'(p0);
        end else begin : nolut
            assign cword[j] = '0;
        end
    end

    // ------------------------------------------------------------------ DSP lanes
    logic signed [PW-1:0] pacc [K];
    for (genvar k = 0; k < K; k++) begin : lane
        wire [LW-1:0] lw = romw[2*J*WB + (K-1-k)*LW +: LW];
        wire signed [WB-1:0] w0 = lw[WB-1:0];
        wire signed [WB-1:0] w1p = lw[LW-1:WB];
        wire signed [AW-1:0] a_full = {w1p, {(FIELD-WB){w0[WB-1]}}, w0};
        wire signed [AW-1:0] a_in = (isx && k >= 2) ? AW'(0) : a_full;
        wire signed [BW-1:0] b_in = isx ? BW'(x_opnd) : BW'($signed(opnd[k]));
        dsp_mac u (.clk(clk), .a(a_in), .b(b_in), .c(cword[k]), .first(ins.first), .en(ins.valid), .p(pacc[k]));
    end

    // ------------------------------------------------------------------ stage 1 (c+3 -> c+4): unpack, left-align, groups of 3
    function automatic logic signed [RW-1:0] lsh(input logic signed [RW-1:0] v, input logic signed [3:0] sh);
        return v <<< sh[2:0];
    endfunction
    logic signed [RW-1:0] u0 [K], u1 [K];
    for (genvar k = 0; k < K; k++) begin : unp
        wire signed [FIELD-1:0] lo = pacc[k][FIELD-1:0];
        assign u0[k] = lsh(RW'(lo), tp.shift);
        assign u1[k] = lsh(RW'($signed(pacc[k][SW-1:FIELD])) + RW'(lo[FIELD-1]), tp.shift);
    end
    localparam int G1 = (K + 2) / 3;
    logic signed [RW-1:0] l1_0 [G1], l1_1 [G1];
    logic signed [RW-1:0] x0_q, x1_q;
    always_ff @(posedge clk) begin
        for (int g = 0; g < G1; g++) begin
            logic signed [RW-1:0] s0, s1;
            s0 = '0; s1 = '0;
            for (int i = 0; i < 3; i++) if (3*g + i < K) begin s0 = s0 + u0[3*g + i]; s1 = s1 + u1[3*g + i]; end
            l1_0[g] <= s0; l1_1[g] <= s1;
        end
        // op X (single products, negative alignment): right shift of the lane values
        x0_q <= RW'(pacc[0]) >>> (-tp.shift);
        x1_q <= RW'(pacc[1]) >>> (-tp.shift);
    end

    // ------------------------------------------------------------------ stage 2 (c+4 -> c+5): sum + bias + projection -> pre; sum -> res
    logic [PREW-1:0] bias_all [0:L*ROWS-1];
    logic signed [PREW-1:0] b0_tbl [0:L-1], b1_tbl [0:L-1];
    initial begin
        if (BIAS_FILE != "") $readmemh(BIAS_FILE, bias_all);
        for (int l = 0; l < L; l++) begin
            b0_tbl[l] = BIAS_FILE != "" ? $signed(bias_all[l*ROWS + ROW0]) : '0;
            b1_tbl[l] = BIAS_FILE != "" ? $signed(bias_all[l*ROWS + ROW0 + 1]) : '0;
        end
    end
    (* ram_style = "distributed" *) logic signed [PREW-1:0] proj0 [0:(1<<PA)-1];
    (* ram_style = "distributed" *) logic signed [PREW-1:0] proj1 [0:(1<<PA)-1];
    wire [PA-1:0] rd_a = {t1.layer[0], t1.t[TB-1:0], 1'b0};
    wire [PA-1:0] rd_e = {t1.layer[0], t1.t[TB-1:0], t1.half};
    wire signed [PREW-1:0] pj0 = t1.clr ? proj0[rd_e] : proj0[rd_a] + proj0[rd_a + 1];
    wire signed [PREW-1:0] pj1 = t1.clr ? proj1[rd_e] : proj1[rd_a] + proj1[rd_a + 1];
    wire signed [PREW-1:0] b0 = b0_tbl[t1.layer];
    wire signed [PREW-1:0] b1 = b1_tbl[t1.layer];
    wire [PA-1:0] wr_a = {t2.layer[0], t2.t[TB-1:0], t2.half};
    wire [PA-1:0] wr_a1 = {t2.layer[0], t2.t[TB-1:0], 1'b1};
    always_ff @(posedge clk) begin
        logic signed [RW-1:0] s0, s1;
        s0 = '0; s1 = '0;
        for (int g = 0; g < G1; g++) begin s0 = s0 + l1_0[g]; s1 = s1 + l1_1[g]; end
        if (t1.op == OP_X) begin res0 <= x0_q; res1 <= x1_q; end
        else begin res0 <= s0; res1 <= s1; end
        pre0 <= s0 + b0 + pj0;
        pre1 <= s1 + b1 + pj1;
        if (t2.valid && (t2.op == OP_PROJ || t2.op == OP_X)) begin
            proj0[wr_a] <= res0;
            proj1[wr_a] <= res1;
        end
        if (t2.valid && t2.op == OP_X) begin
            proj0[wr_a1] <= '0;
            proj1[wr_a1] <= '0;
        end
    end
endmodule
