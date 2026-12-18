// C2 step core top: two direction arrays, the attention/output unit, input registers and counters.
// start (one cycle) begins the static schedule; y_valid pulses with y_fixed (Q.SF normalized output).
module c2_top #(
    parameter int H = 82, L = 4, S = 4, K = 11, J = 0, WB = 6, NSLOT = 128, SCHED_LEN = 512,
    parameter int XF = 15, PF = 14, GB = 9, IB = 11, CB = 16, CF = 12, CIB = 11, HB = 8, HF = 7, EB = 16, RB = 12,
    parameter int VF = 15, SF = 15, WBP = 8, LRW = 16, XSH0 = 4, XSH1 = 4,
    parameter logic signed [31:0] FC_B = 0,
    parameter string ROM_DIR = ""
) (
    input  logic clk,
    input  logic rst,                                // synchronous, active high
    input  logic start,
    input  logic x_we,
    input  logic [3:0] x_idx,
    input  logic signed [c2_pkg::XW-1:0] x_val,
    output logic busy,
    output logic y_valid,
    output logic signed [31:0] y_fixed,
    output logic [15:0] cycles                       // start -> y_valid of the last inference
);
    import c2_pkg::*;
    logic signed [XW-1:0] x_vec [S];
    always_ff @(posedge clk) if (x_we && x_idx < S) x_vec[x_idx] <= x_val;

    logic [S*H*HB-1:0] own_t [2];
    tag_t res_tag [2];
    logic [4*H*PREW-1:0] res_vec [2];
    for (genvar d = 0; d < 2; d++) begin : arr
        direction_array #(.D(d), .H(H), .L(L), .S(S), .K(K), .J(J), .WB(WB), .NSLOT(NSLOT), .SCHED_LEN(SCHED_LEN), .XF(XF),
                          .PF(PF), .GB(GB), .IB(IB), .CB(CB), .CF(CF), .CIB(CIB), .HB(HB), .HF(HF), .LRW(LRW), .XSH(d == 0 ? XSH0 : XSH1), .ROM_DIR(ROM_DIR)) u (
            .clk(clk), .rst(rst), .start(start), .x_vec(x_vec), .own_t_flat(own_t[d]), .oth_t_flat(own_t[1-d]),
            .res_tag(res_tag[d]), .res_vec(res_vec[d]));
    end
    attn_tail #(.H(H), .S(S), .PF(PF), .GB(GB), .IB(IB), .EB(EB), .RB(RB), .HB(HB), .WBP(WBP), .VF(VF), .SF(SF), .FC_B(FC_B), .ROM_DIR(ROM_DIR)) tail (
        .clk(clk), .rst(rst), .start(start), .res_tag(res_tag), .res_vec(res_vec), .own_t(own_t),
        .y_valid(y_valid), .y_fixed(y_fixed));

    logic [15:0] counter;
    always_ff @(posedge clk) begin
        if (rst) begin busy <= 0; counter <= '0; cycles <= '0; end
        else begin
            if (start) begin busy <= 1; counter <= '0; end
            else if (busy) begin
                counter <= counter + 1'b1;
                if (y_valid) begin busy <= 0; cycles <= counter + 1'b1; end
            end
        end
    end
endmodule
