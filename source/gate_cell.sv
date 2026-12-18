// One LSTM cell: four gate lookups on the pre-activations of rows k, H+k, 2H+k, 3H+k (i, f, g, o),
// the cell update in a DSP pair, tanh(c) lookup, and h = o * tanh(c) in a DSP.
// Latency: pre valid -> gates (1) -> m (2) -> c' (3) -> tanh(c') (4) -> m_h (5) -> h (6).
// Reset: synchronous, on the valid chain only; data registers hold with their valid (no reset).
module gate_cell #(
    parameter int GB = 9,        // gate value bits (sigmoid Q0.GB unsigned; tanh Q1.(GB-1) signed)
    parameter int PF = 14,
    parameter int IB = 11,
    parameter int CB = 16,
    parameter int CF = 12,
    parameter int CIB = 11,
    parameter int HB = 8,
    parameter int HF = 7,
    parameter string SIG_FILE = "",
    parameter string TANH_FILE = "",
    parameter string TANHC_FILE = ""
) (
    input  logic clk,
    input  logic rst,
    input  logic pre_valid,
    input  logic clr,                                  // first step of a layer: use c = 0
    input  logic signed [c2_pkg::PREW-1:0] pre_i, pre_f, pre_g, pre_o,
    output logic h_valid,
    output logic signed [HB-1:0] h
);
    import c2_pkg::*;
    localparam int SH = PF + 5 - IB;          // index bins over [-16, 16)
    localparam int SHC = CF + 4 - CIB;        // [-8, 8)
    localparam int SHIG = CF - GB + 1;        // align i*g (2GB-1 fraction) to f*c (GB+CF)
    localparam int SHH = 2 * GB - 1 - HF;     // o*tanh(c) fraction -> HF
    // ------------------------------------------------------------------ tables
    (* rom_style = "block" *) logic [GB-1:0] sig [0:(1<<IB)-1];
    (* rom_style = "block" *) logic [GB-1:0] tnh [0:(1<<IB)-1];
    (* rom_style = "block" *) logic [GB-1:0] tnc [0:(1<<CIB)-1];
    initial begin
        if (SIG_FILE != "") $readmemh(SIG_FILE, sig);
        if (TANH_FILE != "") $readmemh(TANH_FILE, tnh);
        if (TANHC_FILE != "") $readmemh(TANHC_FILE, tnc);
    end
    function automatic logic [IB-1:0] idx(input logic signed [PREW-1:0] pre);
        logic signed [PREW-1:0] s;
        s = (pre >>> SH) + (PREW'(1) <<< (IB - 1));
        if (s < 0) return '0;
        if (s >= (PREW'(1) <<< IB)) return '1;
        return s[IB-1:0];
    endfunction
    function automatic logic [CIB-1:0] idxc(input logic signed [CB-1:0] c);
        logic signed [CB:0] s;
        s = ((CB+1)'(c) >>> SHC) + ((CB+1)'(1) <<< (CIB - 1));
        if (s < 0) return '0;
        if (s >= ((CB+1)'(1) <<< CIB)) return '1;
        return s[CIB-1:0];
    endfunction
    // ------------------------------------------------------------------ valid / control pipeline
    logic [5:0] v;        // v[i]: stage i+1 valid
    logic clr1;
    always_ff @(posedge clk) begin
        if (rst) v <= '0; else v <= {v[4:0], pre_valid};
        clr1 <= clr;
    end
    // ------------------------------------------------------------------ stage 1: gate lookups
    logic [GB-1:0] gi, gf, go;
    logic signed [GB-1:0] gg;
    always_ff @(posedge clk) if (pre_valid) begin
        gi <= sig[idx(pre_i)]; gf <= sig[idx(pre_f)]; go <= sig[idx(pre_o)]; gg <= $signed(tnh[idx(pre_g)]);
    end
    // ------------------------------------------------------------------ stages 2-3: c' = round((f*c + (i*g << SHIG)) >> GB)
    logic signed [CB-1:0] c_q;
    wire signed [CB-1:0] c_use = clr1 ? CB'(0) : c_q;
    (* use_dsp = "yes" *) logic signed [2*GB:0] m_ig;
    (* use_dsp = "yes" *) logic signed [GB+CB:0] m_fc;
    logic signed [GB+CB+4:0] s_c;
    // every stage holds its value until the next step passes (h must stay stable for the next matvec)
    always_ff @(posedge clk) begin
        if (v[0]) begin m_ig <= $signed({1'b0, gi}) * gg; m_fc <= $signed({1'b0, gf}) * c_use; end
        if (v[1]) s_c <= ((GB+CB+5)'(m_fc) + ((GB+CB+5)'(m_ig) <<< SHIG) + ((GB+CB+5)'(1) <<< (GB - 1))) >>> GB;
    end
    function automatic logic signed [CB-1:0] satc(input logic signed [GB+CB+4:0] v);
        if (v > (GB+CB+5)'((1 << (CB-1)) - 1)) return CB'((1 << (CB-1)) - 1);
        if (v < -(GB+CB+5)'(1 << (CB-1))) return CB'(-(1 << (CB-1)));
        return v[CB-1:0];
    endfunction
    wire signed [CB-1:0] c_new = satc(s_c);
    always_ff @(posedge clk) if (v[2]) c_q <= c_new;      // no reset: the first step of a layer uses c = 0 via clr
    // ------------------------------------------------------------------ stage 4: tanh(c'); stages 5-6: h = round(o * tanh(c') >> SHH)
    logic signed [GB-1:0] tc;
    logic [GB-1:0] go_d [3];
    (* use_dsp = "yes" *) logic signed [2*GB:0] m_h;
    logic signed [2*GB+1:0] s_h;
    always_ff @(posedge clk) begin
        if (v[2]) tc <= $signed(tnc[idxc(c_new)]);
        if (v[0]) go_d[0] <= go;
        if (v[1]) go_d[1] <= go_d[0];
        if (v[2]) go_d[2] <= go_d[1];
        if (v[3]) m_h <= $signed({1'b0, go_d[2]}) * tc;
        if (v[4]) s_h <= ((2*GB+2)'(m_h) + ((2*GB+2)'(1) <<< (SHH - 1))) >>> SHH;
    end
    assign h = HB'(s_h);
    assign h_valid = v[5];
endmodule
