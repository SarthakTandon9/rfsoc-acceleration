// One DSP48E2 as a packed multiply-accumulate: P <= (first ? 0 : P) + A*B + C.
// Registers: A and B (input), M (product), P. C and the control enter one cycle after A/B (aligned
// with M). Latency from A/B input to P: 2 cycles.
// Default: behavioral model (simulation and inference). With -DDSP48E2_PRIM the DSP48E2 primitive is
// instantiated explicitly (AREG=BREG=1, MREG=1, CREG=1, PREG=1, OPMODEREG=1; OPMODE Z = first ? 0 : P,
// W = C, X:Y = M; CEP = en) with the same timing.
module dsp_mac (
    input  logic clk,
    input  logic signed [c2_pkg::AW-1:0] a,
    input  logic signed [c2_pkg::BW-1:0] b,
    input  logic signed [c2_pkg::PW-1:0] c,      // sampled one cycle after a/b
    input  logic first,                          // sampled with a/b: this product starts a new sum
    input  logic en,                             // sampled with a/b: accumulate this product
    output logic signed [c2_pkg::PW-1:0] p
);
    import c2_pkg::*;
`ifdef DSP48E2_PRIM
    // control is sampled with a/b: one external register (A/B stage) then the DSP's OPMODE/CE registers (M stage)
    logic first_r, en_r;
    always_ff @(posedge clk) begin first_r <= first; en_r <= en; end
    wire [8:0] opmode = {2'b11, first_r ? 3'b000 : 3'b010, 4'b0101};   // W = C, Z = 0 | P, X:Y = M
    wire [47:0] pw;
    DSP48E2 #(
        .AREG(1), .BREG(1), .CREG(1), .MREG(1), .PREG(1), .OPMODEREG(1), .ALUMODEREG(0), .CARRYINREG(0), .CARRYINSELREG(0),
        .INMODEREG(0), .ADREG(0), .DREG(0), .USE_MULT("MULTIPLY"), .USE_SIMD("ONE48"), .AMULTSEL("A"), .BMULTSEL("B"),
        .PREADDINSEL("A"), .A_INPUT("DIRECT"), .B_INPUT("DIRECT"), .USE_PATTERN_DETECT("NO_PATDET"), .USE_WIDEXOR("FALSE")
    ) u (
        .CLK(clk), .A({{(30-AW){a[AW-1]}}, a}), .B(b), .C(c), .D(27'd0), .P(pw),
        .OPMODE(opmode), .ALUMODE(4'b0000), .INMODE(5'b00000), .CARRYINSEL(3'b000), .CARRYIN(1'b0),
        .CEA1(1'b0), .CEA2(1'b1), .CEB1(1'b0), .CEB2(1'b1), .CEC(1'b1), .CEM(1'b1), .CEP(en_r), .CECTRL(1'b1),
        .CEALUMODE(1'b1), .CECARRYIN(1'b1), .CEINMODE(1'b1), .CEAD(1'b1), .CED(1'b1),
        .RSTA(1'b0), .RSTB(1'b0), .RSTC(1'b0), .RSTM(1'b0), .RSTP(1'b0), .RSTCTRL(1'b0), .RSTALLCARRYIN(1'b0),
        .RSTALUMODE(1'b0), .RSTINMODE(1'b0), .RSTD(1'b0),
        .ACIN(30'd0), .BCIN(18'd0), .PCIN(48'd0), .CARRYCASCIN(1'b0), .MULTSIGNIN(1'b0),
        .ACOUT(), .BCOUT(), .PCOUT(), .CARRYCASCOUT(), .MULTSIGNOUT(), .CARRYOUT(), .OVERFLOW(), .UNDERFLOW(),
        .PATTERNDETECT(), .PATTERNBDETECT(), .XOROUT()
    );
    assign p = pw;
`else
    logic signed [AW-1:0] a_r;
    logic signed [BW-1:0] b_r;
    logic first_r, en_r, first_m, en_m;
    (* use_dsp = "yes" *) logic signed [AW+BW-1:0] m;
    logic signed [PW-1:0] c_r;
    always_ff @(posedge clk) begin
        a_r <= a; b_r <= b; first_r <= first; en_r <= en;
        m <= a_r * b_r; first_m <= first_r; en_m <= en_r;
        c_r <= c;
        if (en_m) p <= (first_m ? PW'(0) : p) + PW'(m) + c_r;
    end
`endif
endmodule
