# LIF-MNIST: Spiking Accelerator with an Unreliable Weight Memory

A real spiking network: rate-coded input spikes over T timesteps, leaky integrate-and-fire
neurons with threshold and soft reset, classification by output spike count. Trained with
surrogate gradients in PyTorch, inference in 79 lines of Verilog.

## The network

```
input  : each pixel fires a spike with probability = pixel/255, independently per timestep
neuron : v <- (v + sum of weights of active inputs) * 0.875      (leaky integration)
         if v >= threshold  ->  emit a spike, v <- v - threshold (soft reset)
output : after T = 8 timesteps, the neuron with the most spikes wins
```

Training uses the standard surrogate-gradient trick: the forward pass uses the hard step
`v >= 1`, and the backward pass uses the derivative of a sigmoid instead, so BPTT works
through the non-differentiable spike. The loss is cross-entropy on the spike counts.

## The hardware

Per timestep the core walks the 784 pixels, one per clock. Each weight-memory word holds
10 signed 8-bit weights, and **the accumulation is gated by the input spike**: a pixel that
does not spike contributes nothing. At the end of each timestep, one cycle applies leak,
threshold, spike and soft reset to all 10 neurons. One image = T x 785 + 1 = 6281 cycles.

Note the counter still visits every pixel, so the cycle count does not shrink with sparsity -
only the arithmetic does. Making the cycle count track spike activity needs a priority
encoder that jumps `idx` to the next spiking pixel, which is left out to keep this simple.

`tstep` is an output: the core tells the testbench which spike frame it needs next, so
the testbench just presents `fr[image*T + tstep]`.

## Files

| file | what it is |
|---|---|
| `train.py` | trains the LIF network, quantizes to int8, flips unreliable bits, writes the `.mem` files |
| `snn.v` | the accelerator (79 lines) |
| `tb_snn.v` | testbench: feeds spike frames, prints accuracy (33 lines) |
| `report.py` | sweeps the bit-error settings, runs xsim for each, writes `report.md` |
| `run.tcl`, `Makefile` | Vivado batch script and shortcuts |

Generated: `weights.mem` (784 lines x 80 bits), `images.mem` (T lines of 784 bits per
image), `labels.mem`, `th.mem` (the firing threshold), `w.npy` (weight cache).

## Unreliable bits

Each weight is 8 bits. The **lowest 2 bits are unreliable** (2 of 8 = 25 % of the weight)
and each of those bits is flipped with probability `--ber`, default 0.25. The other 6 bits
are reliable. The errors are written into `weights.mem`, so **no Verilog change is needed** -
the hardware simply reads a corrupted memory, as it would from a low-voltage MRAM array.

```bash
python3 train.py --lsb 2 --ber 0.25     # default: 25 % of the bits, 25 % flip chance
python3 train.py --lsb 8 --ber 0.25     # every bit unreliable, including the sign bit
```

## How to run (VS Code + Vivado terminal)

### Step 1 - train the weights in VS Code

Put all the files in one folder and open that folder in VS Code (`File > Open Folder`).
Open a terminal inside VS Code (`Ctrl + ~`) and run:

```bash
pip install numpy torch torchvision
python train.py
```

On Linux/macOS use `python3`. This downloads MNIST into `./data`, trains the LIF network
(a couple of minutes on CPU), and writes `weights.mem`, `images.mem`, `labels.mem`,
`th.mem` and the weight cache `w.npy`. The last line it prints is the accuracy of the
int8 model - write it down, the hardware must reproduce it exactly.

### Step 2 - simulate in the Vivado terminal

The simulator tools (`xvlog`, `xelab`, `xsim`) are not on your PATH until you source
Vivado's settings script.

**Windows** - open Command Prompt (`cmd`), then:

```bat
call C:\Xilinx\Vivado\2023.2\settings64.bat
cd C:\path\to\your\project\folder
xvlog snn.v tb_snn.v
xelab -debug typical tb_snn -s tb_sim
xsim tb_sim -tclbatch run.tcl
```

**Linux** - in any terminal (the VS Code one works too):

```bash
source /tools/Xilinx/Vivado/2023.2/settings64.sh
cd /path/to/your/project/folder
xvlog snn.v tb_snn.v
xelab -debug typical tb_snn -s tb_sim
xsim tb_sim -tclbatch run.tcl
```

Adjust the version number and install path to match your machine. The last command prints:

```
accuracy = ... / 200 = ...  %
```

**This number must equal the one `train.py` printed.** `train.py` simulates the same
integer LIF, with the same spike frames, the same `v - (v>>3)` leak and the same
threshold, so any difference means a bug, not noise.

You must run `xsim` from the folder that holds the `.mem` files - `$readmemh` resolves
them relative to the current directory.

With `make` available (Linux, or MSYS/Git-Bash on Windows) the three commands collapse to
`make`, and `make gui` opens the waveform viewer instead.

### Step 3 - the bit-error experiment

```bash
python train.py --lsb 2 --ber 0.25      # 2 of 8 bits unreliable, 25 % flip chance
```

then re-run the `xsim` line from step 2. No re-elaboration is needed: `xsim` re-reads
`weights.mem` at the start of every run, so only `xsim tb_sim -tclbatch run.tcl` has to
be repeated.

To sweep several settings at once and get a table, run `python report.py` from the Vivado
terminal (it needs both `python` and `xsim` on PATH). It writes `report.md`.

### Notes

* `--imgs` in `train.py` must match `IMGS` in `tb_snn.v` - 200 by default; 1000 still
  simulates comfortably.
* `train.py` caches the trained weights in `w.npy`, so only the first run trains. Delete
  `w.npy` to retrain from scratch.
* Expect roughly 88-91 % with no bit errors.

## What the report should show

The point of the experiment is **which** bits fail, not how many fail:

* The 2 LSBs change a weight by at most +/-3 out of a +/-127 range, so even a 25 % flip
  rate costs little accuracy. Spike counts are integers, so small weight noise usually
  does not move a neuron across its threshold at all.
* Extending the unreliable region upward (`--lsb 8`) reaches the **sign bit**: a flipped
  sign turns an excitatory weight into an inhibitory one, the neuron fires at the wrong
  times, and accuracy collapses.

That asymmetry is the argument for a **hybrid memory**: store the sign and high bits in
reliable cells and let the low bits live in cheap, unreliable, low-energy cells.

## On the Zynq-7020

Simulation needs nothing more. To synthesize, make a project with part `xc7z020clg400-1`
and add `snn.v`, keeping `weights.mem` and `th.mem` in the project directory - Vivado turns
the `$readmemh` arrays into initialized block RAM. The 784-bit `spikes` port is practical
only in simulation; on hardware you would stream each spike frame in instead.
