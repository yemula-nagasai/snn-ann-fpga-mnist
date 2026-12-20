# wave.tcl -- waveform for the paper (latency + function), any core.
# Use inside a BEHAVIORAL simulation of tb_power:
#   Flow Navigator -> Run Simulation -> Run Behavioral Simulation 
#   then:  source .../m784/vivado/wave.tcl
# It shows: button press, start, busy (latency window), FSM state,
# time step / group counters, done pulse, predicted digit and LEDs,
# and puts two markers at the start and end of busy.

restart
set C /tb_power/dut/u_core

add_wave_divider "INPUT"
catch {add_wave -radix bin /tb_power/clk}
catch {add_wave -radix bin /tb_power/btnc}

add_wave_divider "CORE"
foreach {sig rad} [list \
    $C/start      bin \
    $C/busy       bin \
    $C/state      unsigned \
    $C/t          unsigned \
    $C/g          unsigned \
    $C/steps_used unsigned \
    $C/done       bin \
    $C/digit      unsigned ] {
    catch {add_wave -radix $rad $sig}
}

add_wave_divider "BOARD OUTPUT"
catch {add_wave -radix bin /tb_power/led}

run all

set t0 [get_value /tb_power/t_start]
set t1 [get_value /tb_power/t_end]
set lat [expr {($t1 - $t0) / 1000.0}]
catch {add_wave_marker -name "busy start" "${t0}ns"}
catch {add_wave_marker -name "busy end"   "${t1}ns"}

puts ""
puts "  ===== WAVEFORM READY ====="
puts "  busy start : $t0 ns"
puts "  busy end   : $t1 ns"
puts "  latency    : $lat us"
puts "  Now click 'Zoom Fit' in the wave window and take the screenshot."
