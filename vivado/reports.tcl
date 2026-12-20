#=============================================================================
# reports.tcl -- utilisation, timing and power (vectorless and with SAIF)
# of the open project. Run in the MAIN Vivado Tcl console after the
# implementation and saif_record.tcl:
#     source C:/rsd_lab/m784/vivado/reports.tcl
# The reports go to <m784>/reports/<project name>/
#=============================================================================
set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set pname [get_property NAME [current_project]]
set pdir  [get_property DIRECTORY [current_project]]
set out   $root/reports/$pname
file mkdir $out

# the SAIF written by saif_record.tcl (post-implementation functional sim)
set saif_file ""
foreach c [list "$pdir/post_impl.saif" \
                "$pdir/$pname.sim/sim_1/impl/func/xsim/post_impl.saif" \
                "$::env(APPDATA)/Xilinx/Vivado/post_impl.saif"] {
    if {[file exists $c]} { set saif_file $c; break }
}
if {$saif_file eq ""} { error "SAIF not found (run saif_record.tcl first)" }
puts "Using SAIF: $saif_file"

open_run impl_1
report_utilization                 -file $out/util.rpt
report_utilization -hierarchical   -file $out/util_hier.rpt
report_timing_summary              -file $out/timing.rpt

reset_switching_activity -all
report_power -hierarchical_depth 3 -file $out/power_vectorless.rpt

read_saif -strip_path tb_power/dut $saif_file
report_power -hierarchical_depth 3 -file $out/power_saif.rpt

puts "\nReports written to $out"
puts "Check power_saif.rpt: Design Nets Matched (> 95%), Confidence Level = High,"
puts "and the u_core line in the hierarchy (core power used for the energy)."
