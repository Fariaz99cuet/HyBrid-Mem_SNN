# train.py : train a 784 -> 10 LIF spiking network (surrogate gradient, rate-coded
# input, T timesteps), quantize to int8, flip unreliable bits, export .mem for Vivado.
import numpy as np, torch, argparse, os
from torchvision import datasets

T, LEAK = 8, 3                  # timesteps, leak: v <- v - (v>>LEAK)  (x0.875)
p = argparse.ArgumentParser()
p.add_argument("--ber",  type=float, default=0.25)  # flip probability of an unreliable bit
p.add_argument("--lsb",  type=int,   default=2)     # how many LSBs are unreliable (2/8 = 25%)
p.add_argument("--imgs", type=int,   default=200)   # test images to export
p.add_argument("--epochs", type=int, default=5)
a = p.parse_args()
rng = np.random.default_rng(0)        # bit errors
frng = np.random.default_rng(1)       # spike frames (same frames for every BER)

def load(tr):
    d = datasets.MNIST("./data", train=tr, download=True)
    return d.data.numpy().reshape(-1, 784) / 255.0, d.targets.numpy()   # spike probability

xte, yte = load(False)

if os.path.exists("w.npy"):                      # train once, reuse for every BER
    w = np.load("w.npy")
else:
    xtr, ytr = load(True)
    X, Y = torch.tensor(xtr, dtype=torch.float32), torch.tensor(ytr)
    wt = torch.zeros(784, 10, requires_grad=True)
    opt = torch.optim.Adam([wt], lr=0.002)
    for e in range(a.epochs):
        for b in torch.randperm(len(X)).split(128):
            x, v, cnt = X[b], 0.0, 0.0
            for t in range(T):
                sp = (torch.rand_like(x) < x).float()            # rate-coded input spikes
                v = (v + sp @ wt) * (1 - 2.0**-LEAK)             # leaky integration
                s = (v >= 1).float()                             # fire
                g = torch.sigmoid(5 * (v - 1))                   # surrogate gradient
                s = s.detach() + g - g.detach()
                cnt, v = cnt + s, v - s                          # count + soft reset
            loss = torch.nn.functional.cross_entropy(cnt, Y[b])
            opt.zero_grad(); loss.backward(); opt.step()
        print(f"epoch {e+1}: loss {loss.item():.3f}")
    w = wt.detach().numpy(); np.save("w.npy", w)

sc = 127.0 / np.abs(w).max()      # scale weights AND threshold together (LIF is scale-equivariant)
q = np.clip(np.round(w * sc), -128, 127).astype(np.int8)
TH = int(round(sc))               # integer threshold, written to th.mem for snn.v
u = q.view(np.uint8).copy()
if a.ber > 0:                                     # bit errors in the unreliable LSBs only
    bits = rng.random((784, 10, 8)) < a.ber
    bits[:, :, a.lsb:] = False
    u ^= np.packbits(bits, axis=2, bitorder="little")[:, :, 0]
qe = u.view(np.int8).astype(np.int32)

fr = (frng.random((a.imgs, T, 784)) < xte[:a.imgs, None, :]).astype(np.uint8)   # spike frames
v = np.zeros((a.imgs, 10), np.int32); cnt = np.zeros((a.imgs, 10), np.int32)
for t in range(T):                                # integer LIF, identical to snn.v
    v = v + fr[:, t] @ qe
    v = v - (v >> LEAK)
    s = (v >= TH).astype(np.int32)
    cnt += s; v -= s * TH
acc = (cnt.argmax(1) == yte[:a.imgs]).mean() * 100
print(f"ber={a.ber} unreliable_lsbs={a.lsb} threshold={TH} accuracy={acc:.2f} %")

open("th.mem", "w").write(f"{TH:06x}\n")
with open("weights.mem", "w") as f:               # one line per pixel: neuron9..neuron0
    for i in range(784):
        f.write("".join(f"{u[i, j]:02x}" for j in range(9, -1, -1)) + "\n")
with open("images.mem", "w") as f:                # T lines per image: pixel783..pixel0
    for i in range(a.imgs):
        for t in range(T):
            f.write("".join(str(b) for b in fr[i, t][::-1]) + "\n")
with open("labels.mem", "w") as f:
    for i in range(a.imgs):
        f.write(f"{yte[i]:x}\n")
