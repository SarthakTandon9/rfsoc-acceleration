// One direction's array: NRP row-pairs, H gate cells, the static schedule sequencer (block ROM), the
// operand mux and one tag pipeline. Results of non-HID ops leave on res_vec with res_tag.
// Reset: synchronous, active high, control registers only (sequencer, valid/tag pipelines).
module direction_array #(
    parameter int D = 0,
    parameter int H = 82,
    parameter int L = 4,
    parameter int S = 4,
    parameter int K = 11,
    parameter int J = 0,
    parameter int WB = 6,
    parameter int NSLOT = 128,
    parameter int SCHED_LEN = 512,
    parameter int XF = 13,
    parameter int PF = 14, GB = 9, IB = 11, CB = 16, CF = 12, CIB = 11, HB = 8, HF = 7,
    parameter int LRW = 16,           // per-lane partial width (generator)
    parameter int XSH = 4,            // right shift aligning this direction's layer-0 input products to Q.PF
    parameter string ROM_DIR = ""
) (
    input  logic clk,
    input  logic rst,
    input  logic start,                                   // cycle 0 of the schedule is the cycle after start
    input  logic signed [c2_pkg::XW-1:0] x_vec [S],       // layer-0 inputs (Q.XF)
    output logic [S*H*HB-1:0] own_t_flat,                 // this direction's latest outputs per t
    input  logic [S*H*HB-1:0] oth_t_flat,                 // the other direction's
    output c2_pkg::tag_t res_tag,
    output logic [4*H*c2_pkg::PREW-1:0] res_vec
);
    import c2_pkg::*;
    localparam int ROWS = 4 * H;
    localparam int NRP = ROWS / 2;
    localparam int CPC = K + J;
    localparam int WMAX = (2 * H + CPC - 1) / CPC;
    localparam int TB = (S > 1) ? $clog2(S) : 1;

    // ------------------------------------------------------------------ sequencer: block ROM, registered read = ins_r
    (* rom_style = "block" *) logic [63:0] sched [0:SCHED_LEN-1];
    initial $readmemh($sformatf("%s/sched_d%0d.mem", ROM_DIR, D), sched);
    logic [$clog2(SCHED_LEN):0] pc;
    logic running;
    always_ff @(posedge clk) begin
        if (rst) begin pc <= '0; running <= 1'b0; end
        else if (start) begin pc <= '0; running <= 1'b1; end
        else if (running) begin
            if (pc == SCHED_LEN - 1) running <= 1'b0; else pc <= pc + 1'b1;
        end
    end
    logic [63:0] sched_q;
    always_ff @(posedge clk) sched_q <= sched[pc];
    logic running_q;
    always_ff @(posedge clk) running_q <= rst ? 1'b0 : running;
    (* max_fanout = 64 *) sched_t ins_r;
    assign ins_r = running_q ? decode(sched_q) : '0;
    // window index within the current op (column block)
    logic [$clog2(WMAX+1):0] win;
    always_ff @(posedge clk) begin
        if (rst) win <= '0;
        else if (ins_r.valid) win <= ins_r.first ? '0 : win + 1'b1;
    end
    wire [$clog2(WMAX+1):0] w_now = ins_r.first ? '0 : win + 1'b1;

    // ------------------------------------------------------------------ state: current h, per-t outputs
    (* max_fanout = 32 *) logic signed [HB-1:0] h_cur [H];
    logic signed [HB-1:0] own_t [S][H];
    logic signed [HB-1:0] oth_t [S][H];
    always_comb begin
        for (int t = 0; t < S; t++) for (int k = 0; k < H; k++) begin
            own_t_flat[(t*H + k)*HB +: HB] = own_t[t][k];
            oth_t[t][k] = $signed(oth_t_flat[(t*H + k)*HB +: HB]);
        end
    end

    // ------------------------------------------------------------------ operand mux (combinational into the DSP input registers)
    logic [OPW-1:0] opnd_r [CPC];
    function automatic logic signed [OPW-1:0] pick(input int col, input int j, input sched_t i);
        logic signed [OPW-1:0] v;
        v = '0;
        unique case (i.src)
            SRC_H:     v = (col < H) ? OPW'(h_cur[col]) : '0;
            SRC_OWN_T: v = (col < H) ? OPW'(own_t[i.t][col]) : '0;
            SRC_OTH_T: v = (col < H) ? OPW'(oth_t[i.t][col]) : '0;
            SRC_X:     v = (j < 2) ? OPW'(x_vec[i.t]) : '0;      // op X: the input on lanes 0 and 1
            default:   v = '0;
        endcase
        return v;
    endfunction
    always_comb for (int j = 0; j < CPC; j++) opnd_r[j] = pick(int'(w_now) * CPC + j, j, ins_r);

    // ------------------------------------------------------------------ one tag pipeline for the array: ins_r (c) -> P (c+3, tg[2]) -> stage 1 (c+4, tg[3]) -> pre/res (c+5, tg[4])
    tag_t tg [5];
    always_ff @(posedge clk) begin
        if (rst) for (int i = 0; i < 5; i++) tg[i] <= '0;
        else begin
            tg[0] <= '{valid: ins_r.valid && ins_r.last, op: ins_r.op, t: ins_r.dest_t, half: ins_r.half,
                       layer: ins_r.layer, clr: ins_r.clr, shift: ins_r.shift, acc: ins_r.acc};
            for (int i = 1; i < 5; i++) tg[i] <= tg[i-1];
        end
    end
    (* max_fanout = 64 *) tag_t tp, t1, t2;
    assign tp = tg[2]; assign t1 = tg[3]; assign t2 = tg[4];

    // ------------------------------------------------------------------ row-pairs
    logic signed [PREW-1:0] pre0 [NRP], pre1 [NRP], res0 [NRP], res1 [NRP];
    for (genvar p = 0; p < NRP; p++) begin : rp
        row_pair #(.K(K), .J(J), .WB(WB), .NSLOT(NSLOT), .S(S), .L(L), .ROWS(ROWS), .ROW0(2*p), .XF(XF), .PF(PF), .HB(HB), .LRW(LRW), .XSH(XSH),
                   .ROM_FILE($sformatf("%s/rom_d%0d_p%0d.mem", ROM_DIR, D, p)),
                   .BIAS_FILE($sformatf("%s/bias_d%0d_p%0d.mem", ROM_DIR, D, p))) u (
            .clk(clk), .ins(ins_r), .opnd(opnd_r), .tp(tp), .t1(t1), .t2(t2),
            .pre0(pre0[p]), .pre1(pre1[p]), .res0(res0[p]), .res1(res1[p]));
    end
    assign res_tag = t2;          // pre/res are valid in the same cycle as tg[4]
    always_comb for (int p = 0; p < NRP; p++) begin
        res_vec[(2*p)*PREW +: PREW] = res0[p];
        res_vec[(2*p+1)*PREW +: PREW] = res1[p];
    end
    function automatic logic signed [PREW-1:0] pre_row(input int r);
        return (r % 2 == 0) ? pre0[r / 2] : pre1[r / 2];
    endfunction

    // ------------------------------------------------------------------ cells
    wire hid_valid = res_tag.valid && res_tag.op == OP_HID;
    logic h_valid [H];
    for (genvar k = 0; k < H; k++) begin : cellu
        gate_cell #(.GB(GB), .PF(PF), .IB(IB), .CB(CB), .CF(CF), .CIB(CIB), .HB(HB), .HF(HF),
                    .SIG_FILE({ROM_DIR, "/sig.mem"}), .TANH_FILE({ROM_DIR, "/tanh_pre.mem"}), .TANHC_FILE({ROM_DIR, "/tanh_cell.mem"})) u (
            .clk(clk), .rst(rst), .pre_valid(hid_valid), .clr(res_tag.clr),
            .pre_i(pre_row(k)), .pre_f(pre_row(H + k)), .pre_g(pre_row(2*H + k)), .pre_o(pre_row(3*H + k)),
            .h_valid(h_valid[k]), .h(h_cur[k]));
    end
`ifdef DEBUG
    always @(posedge clk) begin
        if (hid_valid) $display("RTL d%0d HID l%0d t%0d pre[0:4] %0d %0d %0d %0d pre[H:H+2] %0d %0d (clr %0d)", D, res_tag.layer, res_tag.t,
            $signed(pre_row(0)), $signed(pre_row(1)), $signed(pre_row(2)), $signed(pre_row(3)), $signed(pre_row(H)), $signed(pre_row(H+1)), res_tag.clr);
        if (h_valid[0]) $display("RTL d%0d h t%0d h[0:4] %0d %0d %0d %0d", D, t_d[5], h_cur[0], h_cur[1], h_cur[2], h_cur[3]);
        if (res_tag.valid && res_tag.op != OP_HID) $display("RTL d%0d res op%0d t%0d half%0d rows[0:3] %0d %0d %0d %0d", D, res_tag.op, res_tag.t, res_tag.half,
            $signed(res0[0]), $signed(res1[0]), $signed(res0[1]), $signed(res1[1]));
        if (ins_r.valid && ins_r.first) $display("RTL d%0d issue op%0d src%0d t%0d rom%0d clr%0d shift%0d", D, ins_r.op, ins_r.src, ins_r.t, ins_r.rom, ins_r.clr, ins_r.shift);
    end
`endif
    // the step's t travels with the cell latency (6) to write own_t
    logic [3:0] t_d [6];
    always_ff @(posedge clk) begin
        t_d[0] <= res_tag.t;
        for (int i = 1; i < 6; i++) t_d[i] <= t_d[i-1];
        if (h_valid[0]) for (int k = 0; k < H; k++) own_t[t_d[5][TB-1:0]][k] <= h_cur[k];
    end
endmodule
