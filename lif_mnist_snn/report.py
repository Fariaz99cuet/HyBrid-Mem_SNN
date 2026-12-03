# report.py : sweep the unreliable-bit settings, run Vivado xsim for each, write report.md
import subprocess as sp, sys, re

#          (unreliable LSBs, flip probability)      2 of 8 bits = 25 % of the weight
CONFIGS = [(2, 0.0), (2, 0.1), (2, 0.25), (2, 0.5), (2, 1.0), (4, 0.25), (8, 0.25)]
IMGS = 200                                  # must match IMGS in tb_snn.v

def sh(c): return sp.run(c, shell=True, capture_output=True, text=True).stdout

sh("xvlog snn.v tb_snn.v")
sh("xelab -debug typical tb_snn -s tb_sim")

rows = []
for lsb, ber in CONFIGS:
    py = sh(f"{sys.executable} train.py --lsb {lsb} --ber {ber} --imgs {IMGS}")
    hw = sh("xsim tb_sim -tclbatch run.tcl")
    py = re.search(r"accuracy=([\d.]+)", py).group(1)
    hw = re.search(r"accuracy = \d+ / \d+ = ([\d.]+)", hw).group(1)
    rows.append((lsb, ber, py, hw))
    print(f"{lsb} unreliable bits, BER {ber:<5} python {py} %   xsim {hw} %")

base = float(rows[0][3])
with open("report.md", "w") as f:
    f.write(f"# SNN accelerator accuracy vs weight-memory bit errors ({IMGS} test images)\n\n")
    f.write("| unreliable bits (of 8) | flip probability | Python int8 model | Vivado xsim | drop |\n")
    f.write("|---|---|---|---|---|\n")
    for lsb, ber, py, hw in rows:
        f.write(f"| {lsb} ({lsb*100//8} %) | {ber} | {py} % | {hw} % | {base - float(hw):.2f} |\n")
print("wrote report.md")
