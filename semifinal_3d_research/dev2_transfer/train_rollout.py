"""Build the portable T4 model using only the T2a training bank and R3 train split."""
from argparse import ArgumentParser
from importlib.metadata import version
from pathlib import Path
import json
import math

import numpy as np
from scipy.special import ndtri
from .bank import Reference
from .cases import digest, save, train_split
from .rollout_model import VERSION, BASE_SIGMA, encode_batch
from . import rollout_model

SEED = 82137
EPOCHS = 32
PER_WORLD = 256
BATCH = 512


def simulate_inputs(ref, per_world=PER_WORLD):
    """Fully synthetic public training histories. No held-out observations are used."""
    rng = np.random.default_rng(SEED)
    label = np.repeat(np.arange(len(ref.keys)), per_world)
    size = len(label)
    pick = rng.integers(0, ref.camera.shape[2], (size, 7))
    means = ref.camera[label[:, None], np.array([0, 0, 1, 2, 3, 4, 5])[None, :], pick]
    sig = np.where(rng.random(means.shape) < .5, BASE_SIGMA, rng.uniform(.015, .075, means.shape))
    scale = np.sqrt(np.maximum(0., ref.sigma[label, None]**2-BASE_SIGMA**2)+sig**2)
    y = means+scale*rng.normal(size=means.shape)
    outlier = rng.random(means.shape) < ref.bad[label, None]
    y += outlier*rng.choice([-1., 1.], means.shape)*rng.uniform(.18, .32, means.shape)
    mask = np.zeros_like(means)
    mask[:, 0] = 1.
    mask[:, 1] = rng.random(size) >= .20
    counts = rng.integers(0, 3, size)
    order = rng.random((size, 5)).argsort(axis=1)
    mask[:, 2:] = order < counts[:, None]
    return encode_batch(y, sig, mask), label


def decoder_arrays(ref, worlds):
    if ref.keys.tolist() != [w.key for w in worlds]:
        raise ValueError("Unexpected parameter order")
    def get(key):
        return np.asarray([w.params[key] for w in worlds], float)
    if np.any(get("patch")):
        raise ValueError("Spatial patches unsupported")
    z = ndtri((np.arange(9)+.5)/9)
    a = {k: v for k, v in vars(ref).items() if k != "keys"}
    a.update(jitter=get("jit"), factor=1+get("jit")[:, None]*z/100, wind=get("wind"),
             bounce=get("e"))
    for key in ("yaw", "tilt"):
        for fn in (math.cos, math.sin):
            a[fn.__name__+"_"+key] = np.array([fn(math.radians(q)) for q in get(key)])
    return a


def train(bank, folder, threads=2):
    import torch
    from torch import nn
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    lib = bank/"reference.npz"
    if json.loads((bank/"library.json").read_text())["sha256"] != digest(lib):
        raise ValueError("Training bank digest")
    ref = Reference.load(lib)
    folder.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).parent
    save(folder/"train-plan.json", dict(
        plan=digest(here/"T4.md"), train=digest(Path(__file__)),
        runtime=digest(Path(rollout_model.__file__)), ref=digest(lib), seed=SEED,
        histories=PER_WORLD*len(ref.keys), epochs=EPOCHS, threads=threads,
        versions={name: version(name) for name in ("torch", "numpy", "scipy")}))
    samples, labels = simulate_inputs(ref)
    x, y = torch.from_numpy(samples), torch.from_numpy(labels).long()
    model = nn.Sequential(nn.Linear(x.shape[1], 192), nn.SiLU(),
                          nn.Linear(192, 192), nn.SiLU(),
                          nn.Linear(192, 256), nn.SiLU(), nn.Linear(256, len(ref.keys)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=.0001)
    curve = []
    for epoch in range(EPOCHS):
        total = 0.
        for idx in torch.randperm(len(x)).split(BATCH):
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item()*len(idx)
        curve.append(total/len(x))
        schedule.step()
        if epoch == 0 or (epoch+1) % 4 == 0:
            print("T4 training", epoch+1, "/", EPOCHS, "train cross entropy", curve[-1], flush=True)
    model.eval()
    arrays = decoder_arrays(ref, train_split()["train"])
    for i in range(4):
        arrays[f"w{i}"] = model[2*i].weight.detach().numpy()
        arrays[f"b{i}"] = model[2*i].bias.detach().numpy()
    with (folder/"model.npz").open("xb") as f:
        np.savez_compressed(f, version=VERSION, **arrays)
    # Confirm the numerical runtime does not require Torch.
    from scipy.special import expit
    z = samples[:512]
    for i in range(4):
        z = z@arrays[f"w{i}"].T + arrays[f"b{i}"]
        if i < 3:
            z = z*expit(z)
    with torch.no_grad():
        error = float(np.max(np.abs(z-model(x[:512]).numpy())))
    if error > 1e-3:
        raise ValueError("Neural export mismatch")
    save(folder/"model.json", dict(plan=digest(folder/"train-plan.json"), model=digest(folder/"model.npz"),
        weights=sum(p.numel() for p in model.parameters()), cross_entropy=curve, export_error=error))
    print("T4 model ready", error)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("bank", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    train(a.bank, a.folder, a.threads)
