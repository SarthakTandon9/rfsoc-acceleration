// Attention and output. Collects the attention pre-projections E_d(t) and query terms Q_d from both
// arrays; once both ATTEQ results are in, produces u_t = tanh(E_0(t) + E_1(t) + Q_0 + Q_1 + b) one t
// per cycle, multiplies by v (2H DSP products, 4-input adder tree) for score_t and by fc (LUT
// products) over enc_t = [own_0(t); own_1(t)] for s_t, then softmax over t with a reciprocal table:
// y = (sum_t e_t s_t) / (sum_t e_t) + fc_b.
// Timing from the later ATTEQ result (cycle R): go_u R+1, usum R+2, u R+3, products R+4, tree R+5,6;
// softmax/output +10: y_valid at R + 16.
module attn_tail #(
    parameter int H = 82, S = 4, PF = 14, GB = 9, IB = 11, EB = 16, RB = 12, HB = 8, WBP = 8,
    parameter int VF = 15,            // score fraction bits (v_f + GB - 1)
    parameter int SF = 15,            // s_t fraction bits (fc_f + HF); also the output fraction
    parameter logic signed [31:0] FC_B = 0,
    parameter string ROM_DIR = ""
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    input  c2_pkg::tag_t res_tag [2],
    input  logic [4*H*c2_pkg::PREW-1:0] res_vec [2],
    input  logic [S*H*HB-1:0] own_t [2],
    output logic y_valid,
    output logic signed [31:0] y_fixed
);
    import c2_pkg::*;
    localparam int E2 = 2 * H;
    localparam int TB = (S > 1) ? $clog2(S) : 1;
    // ------------------------------------------------------------------ constants and tables
    logic [PREW-1:0] battn [0:E2-1];
    logic [WBP-1:0] vw [0:E2-1], fcw [0:E2-1];
    (* rom_style = "block" *) logic [GB-1:0] tnh [0:(1<<IB)-1];
    (* rom_style = "block" *) logic [EB-1:0] expt [0:(1<<IB)-1];
    (* rom_style = "block" *) logic [31:0] recip [0:(1<<RB)-1];
    initial begin
        $readmemh({ROM_DIR, "/attn_bias.mem"}, battn);
        $readmemh({ROM_DIR, "/v.mem"}, vw);
        $readmemh({ROM_DIR, "/fc.mem"}, fcw);
        $readmemh({ROM_DIR, "/tanh_pre.mem"}, tnh);
        $readmemh({ROM_DIR, "/exp.mem"}, expt);
        $readmemh({ROM_DIR, "/recip.mem"}, recip);
    end
    localparam int SH = PF + 5 - IB;
    function automatic logic [IB-1:0] idx(input logic signed [PREW-1:0] pre);
        logic signed [PREW-1:0] s;
        s = (pre >>> SH) + (PREW'(1) <<< (IB - 1));
        if (s < 0) return '0;
        if (s >= (PREW'(1) <<< IB)) return '1;
        return s[IB-1:0];
    endfunction
    // ------------------------------------------------------------------ collect E and Q
    logic signed [PREW-1:0] E [2][S][E2];
    logic signed [PREW-1:0] Q [2][E2];
    logic q_ok [2];
    always_ff @(posedge clk) begin
        for (int d = 0; d < 2; d++) begin
            if (res_tag[d].valid && (res_tag[d].op == OP_ATTE || res_tag[d].op == OP_ATTQ))
                for (int k = 0; k < E2; k++) E[d][res_tag[d].t[TB-1:0]][k] <= $signed(res_vec[d][k*PREW +: PREW]);
            if (res_tag[d].valid && res_tag[d].op == OP_ATTQ)
                for (int k = 0; k < E2; k++) Q[d][k] <= $signed(res_vec[d][(E2 + k)*PREW +: PREW]);
        end
    end
    always_ff @(posedge clk) begin
        if (rst || start) begin q_ok[0] <= 0; q_ok[1] <= 0; end
        else for (int d = 0; d < 2; d++) if (res_tag[d].valid && res_tag[d].op == OP_ATTQ) q_ok[d] <= 1;
    end
    // ------------------------------------------------------------------ u_t and the two dot products, all t in parallel
    // go_u: the cycle after both Q have arrived. A: usum/enc (1) B: u lookup (1) C: LUT products (1) D,E: trees (2)
    logic started, go_u;
    always_ff @(posedge clk) begin
        if (rst || start) begin started <= 0; go_u <= 0; end
        else begin
            go_u <= (!started && q_ok[0] && q_ok[1]);
            if (!started && q_ok[0] && q_ok[1]) started <= 1;
        end
    end
    logic [4:0] pv;
    always_ff @(posedge clk) pv <= rst ? 5'b0 : {pv[3:0], go_u};
    logic signed [PREW-1:0] usum [S][E2];
    logic signed [HB-1:0] enc_a [S][E2];
    logic signed [GB-1:0] u [S][E2];
    logic signed [HB-1:0] enc_b [S][E2];
    (* use_dsp = "no" *) logic signed [GB+WBP-1:0] vp [S][E2];
    (* use_dsp = "no" *) logic signed [HB+WBP-1:0] fp [S][E2];
    localparam int G8 = (E2 + 7) / 8;
    localparam int AWD = PREW + 4;
    logic signed [AWD-1:0] v8 [S][G8], f8 [S][G8];
    logic signed [AWD-1:0] score [S], sdot [S];
    always_ff @(posedge clk) begin
        for (int t = 0; t < S; t++) begin
            for (int k = 0; k < E2; k++) usum[t][k] <= E[0][t][k] + E[1][t][k] + Q[0][k] + Q[1][k] + $signed(battn[k]);
            for (int k = 0; k < H; k++) begin
                enc_a[t][k] <= $signed(own_t[0][(t*H + k)*HB +: HB]);
                enc_a[t][H + k] <= $signed(own_t[1][(t*H + k)*HB +: HB]);
            end
            for (int k = 0; k < E2; k++) begin u[t][k] <= $signed(tnh[idx(usum[t][k])]); enc_b[t][k] <= enc_a[t][k]; end
            for (int k = 0; k < E2; k++) begin vp[t][k] <= u[t][k] * $signed(vw[k]); fp[t][k] <= enc_b[t][k] * $signed(fcw[k]); end
            for (int g = 0; g < G8; g++) begin
                logic signed [AWD-1:0] a, b;
                a = '0; b = '0;
                for (int i = 0; i < 8; i++) if (8*g + i < E2) begin a = a + AWD'(vp[t][8*g + i]); b = b + AWD'(fp[t][8*g + i]); end
                v8[t][g] <= a; f8[t][g] <= b;
            end
            begin
                logic signed [AWD-1:0] a, b;
                a = '0; b = '0;
                for (int g = 0; g < G8; g++) begin a = a + v8[t][g]; b = b + f8[t][g]; end
                score[t] <= a; sdot[t] <= b;
            end
        end
    end
    wire go = pv[3];      // score/sdot valid for all t (E/Q written at R+1; usum R+2, u R+3, products R+4, trees R+5, R+6; pv[0] at R+3)
    // ------------------------------------------------------------------ softmax + output pipeline (10 cycles)
    logic [9:0] sv;
    always_ff @(posedge clk) sv <= rst ? 10'b0 : {sv[8:0], go};
    logic signed [AWD-1:0] mx;
    logic signed [AWD-1:0] dd [S];
    localparam int ESH = VF + 4 - IB;
    logic [EB-1:0] e [S];
    logic [EB+3:0] den;
    (* use_dsp = "yes" *) logic signed [EB+AWD:0] prod [S];
    logic signed [EB+AWD:0] prod_q [S];
    logic signed [EB+AWD+3:0] num;
    logic [4:0] kk, kk_q, kk_q2;
    logic [RB-1:0] midx;
    logic [31:0] r;
    localparam int YW = EB + AWD + 4 + 33;
    (* use_dsp = "yes" *) logic signed [YW-1:0] yp;
    logic signed [YW-1:0] yp_q, ysh;
    always_ff @(posedge clk) begin
        // 1: max
        begin
            logic signed [AWD-1:0] m;
            m = score[0];
            for (int t = 1; t < S; t++) if (score[t] > m) m = score[t];
            mx <= m;
        end
        // 2: d_t
        for (int t = 0; t < S; t++) dd[t] <= mx - score[t];
        // 3: e_t
        for (int t = 0; t < S; t++) begin
            logic signed [AWD-1:0] i;
            i = dd[t] >>> ESH;
            e[t] <= (i >= AWD'(1 << IB)) ? '0 : expt[i[IB-1:0]];
        end
        // 4: den, products; 5: products registered; 6: num
        begin
            logic [EB+3:0] dsum;
            dsum = '0;
            for (int t = 0; t < S; t++) dsum = dsum + (EB+4)'(e[t]);
            den <= dsum;
        end
        for (int t = 0; t < S; t++) begin prod[t] <= $signed({1'b0, e[t]}) * sdot[t]; prod_q[t] <= prod[t]; end
        begin
            logic signed [EB+AWD+3:0] nsum;
            nsum = '0;
            for (int t = 0; t < S; t++) nsum = nsum + (EB+AWD+4)'(prod_q[t]);
            num <= nsum;
        end
        // 5: k, mantissa index (from den); 6: reciprocal
        begin
            logic [4:0] k;
            logic [EB+3+RB:0] sh;
            k = 0;
            for (int i = 0; i < EB + 4; i++) if (den[i]) k = 5'(i);
            sh = ((EB+4+RB)'(den) << RB) >> k;
            kk <= k; midx <= sh[RB-1:0];
        end
        r <= recip[midx]; kk_q <= kk;
        // 7: y = num * r ; 8: registered ; 9: round shift by 2RB + k ; 10: + fc_b
        yp <= YW'(num) * YW'($signed({1'b0, r}));
        yp_q <= yp; kk_q2 <= kk_q;
        ysh <= (yp_q + (YW'(1) <<< (2*RB + kk_q2 - 1))) >>> (2*RB + kk_q2);
        y_fixed <= 32'(ysh) + FC_B;
    end
    assign y_valid = sv[9];
`ifdef DEBUG
    always @(posedge clk) begin
        if (go) for (int t = 0; t < S; t++) $display("RTL tail t%0d score %0d sdot %0d", t, score[t], sdot[t]);
        if (sv[3]) $display("RTL tail e %0d %0d %0d %0d", e[0], e[1], e[2], e[3]);
        if (sv[6]) $display("RTL tail den %0d num %0d k %0d midx %0d r %0d", den, num, kk_q, midx, r);
        if (sv[9]) $display("RTL tail y_fixed %0d", y_fixed);
        if (pv[1]) $display("RTL tail t0 u[0:3] %0d %0d %0d enc[0:3] %0d %0d %0d", u[0][0], u[0][1], u[0][2], enc_b[0][0], enc_b[0][1], enc_b[0][2]);
    end
`endif
endmodule
