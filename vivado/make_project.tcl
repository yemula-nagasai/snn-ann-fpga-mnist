#=============================================================================
# make_project.tcl -- creates one Vivado project for one core, with all
# sources, the .hex files (absolute paths), constraints and the power
# testbench, and (optionally) runs synthesis, implementation and bitstream.
#
# Use in the Vivado Tcl console (Vivado 2023.2):
#     set core snn_fast                 ;# snn_fast | snn_base | ann
#     set extra {}                      ;# optional extra defines (ablation)
#     set run_all 1                     ;# 1 = also run synth + impl + bitstream
#     source C:/rsd_lab/m784/vivado/make_project.tcl
#
# Ablation builds of the fast SNN (same core, ideas switched off):
#     set core snn_fast; set extra {EARLY_EXIT=0 MEM_ENABLE=0 EVENT_DRIVEN=0}   ;# P only
#     set core snn_fast; set extra {EARLY_EXIT=0 MEM_ENABLE=0}                  ;# P+E
#     set core snn_fast; set extra {EARLY_EXIT=0}                               ;# P+E+M
#=============================================================================
if {![info exists core]}    {set core snn_fast}
if {![info exists extra]}   {set extra {}}
if {![info exists run_all]} {set run_all 0}

set here [file dirname [file normalize [info script]]]
set root [file dirname $here]
set rtl  $root/rtl
set mem  $root/out784

switch $core {
    snn_fast { set core_file snn_core_fast.v; set def CORE_SNN_FAST }
    snn_base { set core_file snn_core_base.v; set def CORE_SNN_BASE }
    ann      { set core_file ann_core.v;      set def CORE_ANN }
    default  { error "core must be snn_fast, snn_base or ann" }
}
set tag ""
foreach d $extra { append tag "_" [string tolower [string map {= "" _ ""} $d]] }
set name "p_${core}${tag}"
set pdir $root/projects/$name

# absolute paths of the memory files -> rtl/mem_paths.vh
set f [open $rtl/mem_paths.vh w]
puts $f "// written by make_project.tcl"
foreach {d fn} {SNN_W1_FILE snn_w1.hex SNN_W2_FILE snn_w2.hex
                SNN_W1_FLAT_FILE snn_w1_flat.hex SNN_W2_FLAT_FILE snn_w2_flat.hex
                SNN_B1_FILE snn_b1.hex SNN_B2_FILE snn_b2.hex
                ANN_W1_FILE ann_w1.hex ANN_W2_FILE ann_w2.hex
                ANN_B1_FILE ann_b1.hex ANN_B2_FILE ann_b2.hex
                PRELOAD_FILE preload_image.hex} {
    if {![file exists $mem/$fn]} { close $f; error "missing $mem/$fn -- copy the out784 folder from Colab first" }
    puts $f "`define $d \"$mem/$fn\""
}
puts $f "`include \"$mem/snn_defs_trained.vh\""
close $f

create_project $name $pdir -part xc7a100tcsg324-1 -force
add_files -norecurse [list $rtl/defs784.vh $rtl/mem_paths.vh $rtl/uart_rx784.v $rtl/uart_tx.v \
                           $rtl/seg7.v $rtl/top_uart.v $rtl/$core_file]
add_files -fileset constrs_1 -norecurse $rtl/nexys_a7.xdc
set defs [concat $def $extra]
set_property include_dirs [list $rtl] [get_filesets sources_1]
set_property verilog_define $defs [get_filesets sources_1]
set_property top top_uart [get_filesets sources_1]

add_files -fileset sim_1 -norecurse $rtl/tb_power.v
set_property include_dirs [list $rtl] [get_filesets sim_1]
set_property verilog_define $defs [get_filesets sim_1]
set_property top tb_power [get_filesets sim_1]
set_property -name {xsim.simulate.runtime} -value {0 ns} -objects [get_filesets sim_1]
update_compile_order -fileset sources_1

puts "\nProject $name created in $pdir  (defines: $defs)"
if {$run_all} {
    launch_runs synth_1 -jobs 4
    wait_on_run synth_1
    launch_runs impl_1 -to_step write_bitstream -jobs 4
    wait_on_run impl_1
    puts "Bitstream: $pdir/$name.runs/impl_1/top_uart.bit"
} else {
    puts "Next: Flow Navigator -> Generate Bitstream (runs synthesis + implementation)."
}
