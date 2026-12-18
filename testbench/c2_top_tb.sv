`timescale 1ns/1ps
// Runs every window of vectors.csv through c2_top and requires exact y_fixed; reports cycles.
module c2_top_tb #(
    parameter int H = 82, L = 4, S = 4, K = 11, J = 0, WB = 6, NSLOT = 128, SCHED_LEN = 512,
    parameter int XF = 15, PF = 14, GB = 9, IB = 11, CB = 16, CF = 12, CIB = 11, HB = 8, HF = 7, EB = 16, RB = 12,
    parameter int VF = 15, SF = 15, WBP = 8, LRW = 16, XSH0 = 4, XSH1 = 4,
    parameter logic signed [31:0] FC_B = 0,
    parameter string ROM_DIR = ""
);
    import c2_pkg::*;
    logic clk = 0, rst = 1; always #5 clk = ~clk;
    logic start = 0, x_we = 0; logic [3:0] x_idx = 0; logic signed [XW-1:0] x_val = 0;
    logic busy, y_valid; logic signed [31:0] y_fixed; logic [15:0] cycles;
    c2_top #(.H(H), .L(L), .S(S), .K(K), .J(J), .WB(WB), .NSLOT(NSLOT), .SCHED_LEN(SCHED_LEN), .XF(XF), .PF(PF), .GB(GB), .IB(IB),
             .CB(CB), .CF(CF), .CIB(CIB), .HB(HB), .HF(HF), .EB(EB), .RB(RB), .VF(VF), .SF(SF), .WBP(WBP), .LRW(LRW), .XSH0(XSH0), .XSH1(XSH1), .FC_B(FC_B), .ROM_DIR(ROM_DIR)) dut (
        .clk(clk), .rst(rst), .start(start), .x_we(x_we), .x_idx(x_idx), .x_val(x_val),
        .busy(busy), .y_valid(y_valid), .y_fixed(y_fixed), .cycles(cycles));

    int fd, code, n = 0, fails = 0, target, yf, waited; string line, xs; logic [31:0] y_exp; real y_nm;
    logic [23:0] xw [16];
    initial begin
        repeat (4) @(negedge clk); rst = 0; repeat (2) @(negedge clk);
        fd = $fopen({ROM_DIR, "/vectors.csv"}, "r");
        if (fd == 0) $fatal(1, "cannot open vectors.csv");
        code = $fgets(line, fd);
        while (!$feof(fd)) begin
            code = $fgets(line, fd);
            if (code == 0) break;
            // target,x_hex...,y_fixed_hex,yf,y_nm  (x_hex is S space-separated 6-hex words)
            if (S == 4) code = $sscanf(line, "%d,%h %h %h %h,%h,%d,%f", target, xw[0], xw[1], xw[2], xw[3], y_exp, yf, y_nm);
            else if (S == 3) code = $sscanf(line, "%d,%h %h %h,%h,%d,%f", target, xw[0], xw[1], xw[2], y_exp, yf, y_nm);
            else if (S == 9) code = $sscanf(line, "%d,%h %h %h %h %h %h %h %h %h,%h,%d,%f", target, xw[0], xw[1], xw[2], xw[3], xw[4], xw[5], xw[6], xw[7], xw[8], y_exp, yf, y_nm);
            else if (S == 7) code = $sscanf(line, "%d,%h %h %h %h %h %h %h,%h,%d,%f", target, xw[0], xw[1], xw[2], xw[3], xw[4], xw[5], xw[6], y_exp, yf, y_nm);
            if (code < S + 3) continue;
            for (int t = 0; t < S; t++) begin
                @(negedge clk); x_we = 1; x_idx = t[3:0]; x_val = XW'($signed(xw[t][XW-1:0]));
            end
            @(negedge clk); x_we = 0; start = 1; @(negedge clk); start = 0;
            waited = 0;
            while (!y_valid && waited < 20000) begin @(negedge clk); waited++; end
            if (!y_valid) $fatal(1, "timeout on window %0d", target);
            n++;
            @(negedge clk);
            if (y_fixed !== $signed(y_exp)) begin fails++; $display("FAIL target %0d: rtl=%08h expected=%08h (cycles %0d)", target, y_fixed, y_exp, cycles); end
            else if (n <= 3 || n % 20 == 0) $display("PASS target %0d: %08h cycles=%0d", target, y_fixed, cycles);
            @(negedge clk);
        end
        $fclose(fd);
        $display("c2_top_tb: %0d windows, %0d failures, cycles=%0d", n, fails, cycles);
        if (fails || n == 0) $fatal(1, "c2_top_tb FAILED");
        $finish;
    end
endmodule
