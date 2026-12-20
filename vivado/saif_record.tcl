#=============================================================================
# saif_record.tcl -- records the switching activity (SAIF) while the core is
# busy (LED[15] = 1) in the POST-IMPLEMENTATION functional simulation.
#
# 1. Flow Navigator -> Run Simulation -> Run Post-Implementation Functional
#    Simulation  (simulation top = tb_power, already set by make_project.tcl)
# 2. In the SIMULATOR Tcl console:
#        set window_us 0          ;# 0 = whole busy time (fast SNN, ANN)
#                                 ;# baseline SNN: set window_us 200
#        source C:/rsd_lab/m784/vivado/saif_record.tcl
#
# The baseline SNN is busy for 65.5 ms, far too long for a gate-level
# simulation, so only a 200 us window is recorded. Its work is the same in
# every neuron and every step, so the average power of the window is the
# average power of the whole image.
#=============================================================================
if {![info exists window_us]} {set window_us 0}
# save next to the project (.xpr), so reports.tcl always finds it
if {[catch {set saif_file "[get_property DIRECTORY [current_project]]/post_impl.saif"}]} {
    set saif_file [file normalize "./post_impl.saif"]
}

proc busy {} { return [string index [get_value -radix bin /tb_power/led] 0] }

restart
run 1 us                                   ;# reset; BTNC is pressed at 1 us
while {[busy] ne "1"} { run 20 ns }
set t0 [current_time]
puts "busy rose at $t0"

open_saif $saif_file
log_saif [get_objects -r /tb_power/dut/*]
if {$window_us > 0} {
    run $window_us us
    puts "recorded a window of $window_us us"
} else {
    while {[busy] eq "1"} { run 20 ns }
    puts "busy fell at [current_time]"
}
close_saif
if {$window_us == 0} { run all }           ;# testbench prints busy time + digit
puts "\nSAIF written to: $saif_file"
puts "Now close the simulation and run reports.tcl in the Vivado Tcl console."
