# Out-of-context synthesis of the C2 step core (c2_top) or one row_pair, Vivado 2022.2, Linux.
#   make synth CFG=c2b_fast_k11_j6 TOP=c2_top PERIOD=3.333 RUN=s1
# Env: C2_CFG (build dir name), C2_TOP (c2_top | row_pair), C2_PERIOD (ns), C2_RUN, C2_PRIM (1 = DSP48E2 primitive)
set repo [file normalize [file join [file dirname [info script]] ../..]]
cd $repo
proc env_or {k d} { if {[info exists ::env($k)] && $::env($k) ne ""} { return $::env($k) } ; return $d }
set cfg [env_or C2_CFG c2b_fast_k11_j6]
set top [env_or C2_TOP c2_top]
set period [env_or C2_PERIOD 3.333]
set run [env_or C2_RUN s1]
set prim [env_or C2_PRIM 0]
set dir [file join build $cfg]
if {![file exists [file join $dir params.json]]} { error "run make gen first: $dir/params.json missing" }
set out [file join $dir vivado $run $top]
file mkdir $out
set reports [file join $out reports]
file mkdir $reports
set generics [exec python3 scripts/gen/params_tcl.py $dir]
set part xczu48dr-ffvg1517-2-e
create_project -in_memory -part $part
set_param general.maxThreads 8
if {$prim} { set_property verilog_define {DSP48E2_PRIM=1} [current_fileset] }
read_verilog -sv [list source/c2_pkg.sv source/dsp_mac.sv source/row_pair.sv source/gate_cell.sv source/direction_array.sv source/attn_tail.sv source/c2_top.sv]
set f [open [file join $out clock.xdc] w]
puts $f "create_clock -period $period -name clk \[get_ports clk\]"
close $f
read_xdc [file join $out clock.xdc]
set gl [list ROM_DIR=$dir]
foreach g $generics { lappend gl $g }
if {$top eq "row_pair"} {
    # one row-pair with its ROM: the DSP/LUT lane cell, tree and pre-add; the timing-critical block
    set gl [list K=[dict get [join [lmap x $generics {split $x =}]] K] J=[dict get [join [lmap x $generics {split $x =}]] J] \
            WB=[dict get [join [lmap x $generics {split $x =}]] WB] NSLOT=[dict get [join [lmap x $generics {split $x =}]] NSLOT] \
            S=[dict get [join [lmap x $generics {split $x =}]] S] L=[dict get [join [lmap x $generics {split $x =}]] L] \
            ROWS=[expr {4 * [dict get [join [lmap x $generics {split $x =}]] H]}] ROW0=0 XF=[dict get [join [lmap x $generics {split $x =}]] XF] \
            PF=[dict get [join [lmap x $generics {split $x =}]] PF] ROM_FILE=$dir/rom_d0_p0.mem BIAS_FILE=$dir/bias_d0.mem]
}
synth_design -top $top -part $part -mode out_of_context -generic $gl
write_checkpoint -force [file join $out synth.dcp]
report_utilization -file [file join $reports utilization.rpt]
report_utilization -hierarchical -max_depth 3 -file [file join $reports utilization_hier.rpt]
report_timing_summary -delay_type max -report_unconstrained -max_paths 20 -file [file join $reports timing.rpt]
report_timing -delay_type max -max_paths 50 -nworst 1 -file [file join $reports worst_paths.rpt]
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "SYNTH DONE: $top $cfg period $period ns, post-synthesis WNS $wns (estimate, not routed)"
