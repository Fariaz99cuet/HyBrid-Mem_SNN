# LIF-MNIST: Spiking Accelerator with an Unreliable Weight Memory

A small spiking neural network (SNN) for MNIST digit classification, implemented in Verilog and verified in Vivado simulation. The project studies what happens to accuracy when part of the weight memory is unreliable, which is the idea behind hybrid reliable/unreliable memories for low-energy accelerators.

- Trained in PyTorch with surrogate gradients
- Inference core in about 80 lines of Verilog
- RTL checked against a bit-exact integer model in Python
- Bit errors injected into the weight memory image, so the RTL itself stays unchanged

> **Status:** RTL simulation only (Vivado `xsim`). The design has not been synthesized, placed or run on a board.

## How it works

**Network:** one layer, 784 inputs to 10 leaky integrate-and-fire (LIF) output neurons, run for T = 8 timesteps.

```
input   each pixel fires a spike with probability pixel/255, independently at every timestep
neuron  v <- (v + sum of weights of spiking inputs) - (v >> 3)      integrate and leak
        if v >= threshold: emit a spike, v <- v - threshold         fire and soft reset
output  the neuron with the most spikes after T timesteps is the predicted digit
```

**Training** (`train.py`): the spike step is not differentiable, so the forward pass uses the hard threshold and the backward pass uses the derivative of a sigmoid (surrogate gradient). The loss is cross-entropy on the output spike counts, trained through time. Weights are then quantized to signed 8-bit integers. The firing threshold is scaled together with the weights (the LIF dynamics are scale-equivariant) and saved to `th.mem`.

**Hardware** (`snn.v`): each timestep the core steps through the 784 pixels, one per clock cycle. The memory word for a pixel holds the 10 signed 8-bit weights for that pixel, and the accumulation is gated by the input spike, so a non-spiking pixel adds nothing. One extra cycle per timestep applies leak, threshold, spike and soft reset to all 10 neurons. One image takes `8 x 785 + 1 = 6281` clock cycles.

**Unreliable memory:** the lowest `N` bits of every 8-bit weight are unreliable, and each of those bits is flipped with probability `BER`. The flips are applied in Python when `weights.mem` is written, so the hardware simply reads a corrupted memory.

## Results

Accuracy on the first 200 MNIST test images, with the weights corrupted as described above. The Python column is the software integer model; the `xsim` column is the Verilog RTL simulated in Vivado.

| Unreliable bits (of 8) | Flip probability | Python int8 model | Vivado xsim |
|---|---|---|---|
| 2 | 0.0 | 93.50 % | 93.50 % |
| 2 | 0.1 | 94.50 % | 94.50 % |
| 2 | 0.25 | 92.50 % | 92.50 % |
| 2 | 0.5 | 93.00 % | 93.00 % |
| 2 | 1.0 | 92.00 % | 92.00 % |
| 4 | 0.25 | 91.00 % | 91.00 % |
| 8 | 0.25 | 21.00 % | 21.00 % |

- The RTL and the software model agree on every row, which verifies the Verilog.
- Errors confined to the low-order bits barely change accuracy, even when those bits flip every time. A flip in the two lowest bits changes a weight by at most 3 out of a range of +/-127.
- When all eight bits are unreliable, which includes the sign bit and the high bits, accuracy collapses.
- With only 200 test images, one image is 0.5 %, so differences of one or two points are within noise.

## Repository layout

| File | Purpose |
|---|---|
| `train.py` | Trains the LIF network, quantizes it, injects bit errors, writes the `.mem` files |
| `snn.v` | The accelerator (Verilog) |
| `tb_snn.v` | Testbench: feeds spike frames and prints accuracy |
| `report.py` | Sweeps the bit-error settings, runs `xsim` for each and writes `report.md` |
| `run.tcl` | Batch script for `xsim` |
| `Makefile` | Shortcuts for Linux/macOS |

`train.py` generates `weights.mem`, `images.mem`, `labels.mem` and `th.mem`, and caches the trained weights in `w.npy`.

## Requirements

- Python 3 with `numpy`, `torch` and `torchvision` (MNIST is downloaded automatically)
- Xilinx Vivado with the `xsim` simulator (developed with Vivado 2025.2)

## Run it

**1. Train and export** (any terminal with the Python environment active):

```bash
pip install numpy torch torchvision
python train.py                       # default: 2 unreliable bits, flip probability 0.25
python train.py --lsb 4 --ber 0.25    # 4 unreliable bits
python train.py --ber 0               # error-free baseline
```

The last line printed is the accuracy of the int8 model. Options: `--lsb` (number of unreliable low bits), `--ber` (flip probability), `--imgs` (number of test images exported, must match `IMGS` in `tb_snn.v`).

**2. Simulate in Vivado.** Run these from the project folder, after loading the Vivado environment (`settings64.bat` on Windows, `settings64.sh` on Linux):

```bash
xvlog snn.v tb_snn.v
xelab -debug typical tb_snn -s tb_sim
xsim tb_sim -tclbatch run.tcl
```

The testbench prints a line like `accuracy = 185 / 200 = 92.50 %`. It must equal the accuracy printed by `train.py` for the same settings.

After changing the bit-error settings you only need to re-run `train.py` and the `xsim` line, because `xsim` re-reads `weights.mem` on every run.

**3. Sweep several settings and get a table.** Run this from a shell where both Python and the Vivado tools are available:

```bash
python report.py
```

It writes `report.md`.

## Limitations

- Simulation only: no synthesis, implementation, timing or resource numbers yet.
- The cycle count is fixed at 6281 per image. The counter visits every pixel, so only the arithmetic is skipped for non-spiking inputs, not the cycles.
- The `spikes` port is 784 bits wide, which is practical in simulation but not as chip pins. A hardware version would stream each spike frame in.
- Single-layer network, evaluated on 200 test images.
- Bit errors are applied once to the stored weights, not randomly on every memory read.

## License

Add a license of your choice (for example MIT) before publishing.
