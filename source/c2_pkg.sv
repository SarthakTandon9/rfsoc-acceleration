// C2 step core: shared constants. Mirrors scripts/gen/gen.py (ops, sources, schedule word layout,
// pipeline latencies). Model/format dimensions are module parameters from params.json.
package c2_pkg;
    localparam int AW    = 27;    // DSP A operand (two packed weights)
    localparam int BW    = 18;    // DSP B operand (activation)
    localparam int PW    = 48;    // DSP P
    localparam int OPW   = 18;    // operand bus element = the DSP B operand (hidden state, or the 18-bit input for op X)
    localparam int XW    = 18;    // layer-0 input element width (Q5.XF), the DSP B operand
    localparam int PREW  = 24;    // pre-activation / projection / bias width (Q.PF)

    // ops
    localparam logic [2:0] OP_NOP = 3'd0, OP_HID = 3'd1, OP_PROJ = 3'd2, OP_X = 3'd3, OP_ATTE = 3'd4,
                           OP_ATTQ = 3'd5, OP_VDOT = 3'd6, OP_SDOT = 3'd7;
    // operand bus sources
    localparam logic [3:0] SRC_H = 4'd0, SRC_OWN_T = 4'd1, SRC_OTH_T = 4'd2, SRC_X = 4'd3, SRC_U = 4'd4, SRC_ENC = 4'd5, SRC_ZERO = 4'd6;

    // schedule word (64-bit): valid[0] op[3:1] rom[11:4] src[15:12] t[19:16] half[20] dest_t[24:21]
    // last[25] first[26] layer[28:27] clr[29] shift[33:30] (signed: result alignment to Q.PF)
    typedef struct packed {
        logic        acc;
        logic signed [3:0] shift;
        logic        clr;
        logic [1:0]  layer;
        logic        first;
        logic        last;
        logic [3:0]  dest_t;
        logic        half;
        logic [3:0]  t;
        logic [3:0]  src;
        logic [7:0]  rom;
        logic [2:0]  op;
        logic        valid;
    } sched_t;

    function automatic sched_t decode(input logic [63:0] w);
        decode.valid = w[0]; decode.op = w[3:1]; decode.rom = w[11:4]; decode.src = w[15:12]; decode.t = w[19:16];
        decode.half = w[20]; decode.dest_t = w[24:21]; decode.last = w[25]; decode.first = w[26];
        decode.layer = w[28:27]; decode.clr = w[29]; decode.shift = w[33:30]; decode.acc = w[34];
    endfunction

    // tag that follows an op from issue to its result
    typedef struct packed {
        logic        valid;
        logic [2:0]  op;
        logic [3:0]  t;
        logic        half;
        logic [1:0]  layer;
        logic        clr;
        logic signed [3:0] shift;
        logic        acc;
    } tag_t;

    function automatic logic signed [15:0] sat16(input logic signed [31:0] v);
        if (v > 32'sd32767) return 16'sd32767;
        if (v < -32'sd32768) return -16'sd32768;
        return v[15:0];
    endfunction
endpackage
