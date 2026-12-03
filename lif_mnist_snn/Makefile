# Makefile : train in Python, simulate in Vivado xsim
# usage:  make          -> train (if needed) + one simulation
#         make report   -> sweep bit errors, write report.md
#         make gui      -> waveform viewer
#         make clean

sim: weights.mem
	xvlog snn.v tb_snn.v
	xelab -debug typical tb_snn -s tb_sim
	xsim tb_sim -tclbatch run.tcl

report: weights.mem
	python3 report.py

gui: weights.mem
	xvlog snn.v tb_snn.v
	xelab -debug typical tb_snn -s tb_sim
	xsim tb_sim -gui

weights.mem:
	python3 train.py

clean:
	rm -rf xsim.dir *.jou *.log *.pb *.wdb .Xil

.PHONY: sim report gui clean
