"""Is the GPU actually faster? Times one training step for each network.

Close other heavy programs first, or the numbers will be too slow.

Run it:  python3 -m experiments.device_speed
"""

import time

import torch
from torch import nn

from experiments import log
from players.networks import CNN, GRU, NETWORKS

BATCH = 1024
STEPS = 20


class PackedGRU(GRU):
    """The usual advice: pack the sequences so the GRU skips the padding."""

    def read(self, x, real):
        lengths = real.sum((1, 2)).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        return nn.utils.rnn.pad_packed_sequence(self.reader(packed)[0], batch_first=True, total_length=x.shape[1])[0]


class ConvCNN(CNN):
    """Our CNN with PyTorch's own Conv1d for the sliding window. Same sums."""

    def __init__(self, size=256, **settings):
        super().__init__(size, **settings)
        for block in self.blocks:
            conv = nn.Conv1d(size, size, kernel_size=3, padding=1)
            block.forward = lambda x, real, b=block, c=conv: (
                x + b.dropout(b.mix(nn.functional.gelu(c(b.norm(x).transpose(1, 2)).transpose(1, 2))))
            ) * real
            block.conv = conv


def boards_per_second(make, device):
    torch.manual_seed(0)
    net = make(size=256, question="letters").to(device)
    optimizer = torch.optim.AdamW(net.parameters())
    lengths = torch.randint(3, 13, (BATCH, 1))
    tokens = (torch.randint(1, 28, (BATCH, 12)) * (torch.arange(12) < lengths)).to(device)
    tried = (torch.rand(BATCH, 26) < 0.3).to(device)
    answers = torch.rand(BATCH, 26).round().to(device)

    def wait():  # GPU work runs in the background, so wait for it before reading the clock
        if device == "mps":
            torch.mps.synchronize()

    for step in range(STEPS + 5):
        if step == 5:  # the first few steps include one-off setup
            wait()
            started = time.time()
        loss = nn.functional.binary_cross_entropy_with_logits(net(tokens, tried), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    wait()
    return BATCH * STEPS / (time.time() - started)


if __name__ == "__main__":
    versions = {**NETWORKS, "GRU, packed": PackedGRU, "CNN, Conv1d": ConvCNN}
    for name, make in versions.items():
        speeds = {device: boards_per_second(make, device) for device in ("cpu", "mps")}
        log.save("device_speed", name, speeds)
        print(f"{name:<14} CPU {speeds['cpu']:>8,.0f}   GPU {speeds['mps']:>8,.0f} boards/s", flush=True)
