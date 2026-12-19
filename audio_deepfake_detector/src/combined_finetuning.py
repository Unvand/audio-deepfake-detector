"""№27. Частичное дообучение с реального сигнала, исходная точка — C/15."""

import io
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from . import combined_external as source
from . import combined_xlsr as c
from .combined_dataset import check
from .training_metrics import aggregate_source_scores


@dataclass(frozen=True)
class Config:
    layers: int = 2
    epochs: int = 5
    patience: int = 2
    encoder_lr: float = 2e-6
    head_lr: float = 2e-5
    decay: float = 1e-4
    dropout: float = 0.2
    batch: int = 2
    accumulation: int = 8
    seed: int = 42
    clip: float = 1.0
    warmup: float = 0.1
    fp16: bool = True
    workers: int = 2
    save_steps: int = 600
    noise: float = 0.0
    gain: float = 0.0
    codec: float = 0.0
    resample: float = 0.0
    pauses: float = 0.0
    band: float = 0.0
    room: float = 0.0

    def __post_init__(self):
        check(
            self.layers in (0, 2, 4, 6)
            and min(
                self.epochs,
                self.patience,
                self.batch,
                self.accumulation,
                self.save_steps,
            )
            >= 1
            and self.workers >= 0,
            "Режим или размер пакета",
        )
        check(
            min(self.clip, self.head_lr, self.encoder_lr) > 0
            and self.decay >= 0
            and 0 <= self.warmup < 1
            and 0 <= self.dropout < 1,
            "Параметры оптимизации",
        )
        check(
            all(
                0 <= p <= 1
                for p in (
                    self.noise,
                    self.gain,
                    self.codec,
                    self.resample,
                    self.pauses,
                    self.band,
                    self.room,
                )
            ),
            "Вероятности от 0 до 1",
        )


def augment(x, cfg, rng):
    """Только валидный сигнал train. Функция не получает метку и корпус."""
    if cfg.band and rng.random() < cfg.band:
        from scipy.signal import butter, sosfilt

        x = sosfilt(butter(4, rng.uniform(3200, 7000), fs=16000, output="sos"), x)
    if cfg.room and rng.random() < cfg.room:
        from scipy.signal import fftconvolve

        ir = rng.normal(size=4800) * np.exp(-np.arange(4800) / 700) * 0.02
        ir[0] = 1
        x = fftconvolve(x, ir)[: len(x)]
    if rng.random() < cfg.pauses and len(x) >= 3200:
        energy = np.mean(x[: len(x) // 320 * 320].reshape(-1, 320) ** 2, axis=1)
        silent = np.flatnonzero(energy[2:-2] < energy.max() * 1e-4) + 2
        if silent.size:
            i = int(rng.choice(silent)) * 320
            x = (
                np.concatenate((x[:i], x[i + 320 :]))
                if len(x) > 63680 or rng.random() < 0.5
                else np.insert(x, i, np.zeros(320))
            )
    if rng.random() < cfg.gain:
        x = x * float(10 ** (rng.uniform(-3, 3) / 20))
    if rng.random() < cfg.noise:
        rms = np.sqrt(np.mean(x**2))
        x = x + rng.normal(0, rms * 10 ** (-rng.uniform(20, 35) / 20), len(x)).astype(
            "float32"
        )
    if rng.random() < cfg.resample:
        x = resample_poly(resample_poly(x, 3, 4), 4, 3)[: len(x)]
    if rng.random() < cfg.codec:
        buf = io.BytesIO()
        sf.write(buf, x, 16000, format="WAV", subtype="ULAW")
        buf.seek(0)
        x = sf.read(buf, dtype="float32")[0]
    return np.clip(x, -1, 1).astype("float32")


class Audio(Dataset):
    def __init__(self, rows, data, cfg, epoch=0, offset=0):
        self.rows = list(rows.itertuples())
        self.data = data
        self.cfg = cfg
        self.epoch = epoch
        self.offset = offset
        check(rows.split.eq("train" if epoch else "validation").all(), "Чужой split")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        x = c.waveform(row, self.data)
        n = row.samples
        if self.epoch and any(
            (
                self.cfg.noise,
                self.cfg.gain,
                self.cfg.codec,
                self.cfg.resample,
                self.cfg.pauses,
                self.cfg.band,
                self.cfg.room,
            )
        ):
            rng = np.random.default_rng([self.cfg.seed, self.epoch, i + self.offset])
            x = augment(x[:n], self.cfg, rng)
            n = len(x)
            x = np.pad(x, (0, 64000 - n))
        return x, n, float(row.label_id)


class Detector(nn.Module):
    def __init__(self, encoder, head, cfg):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.head = head.requires_grad_(bool(cfg.layers))
        self.head[2].p = cfg.dropout
        blocks = encoder.encoder.layers
        check(len(blocks) >= cfg.layers, "Недостаточно слоёв")
        for b in list(blocks)[len(blocks) - cfg.layers :]:
            b.requires_grad_(True)
        self.eval()

    def train(self, mode=True):
        # eval отключает LayerDrop, SpecAugment и внутренний dropout, сохраняя autograd.
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, x, lengths):
        mask = torch.arange(x.shape[1], device=x.device)[None, :] < lengths[:, None]
        h = self.encoder(x, attention_mask=mask.long()).last_hidden_state.float()
        frames = self.encoder._get_feat_extract_output_lengths(lengths)
        valid = torch.arange(h.shape[1], device=h.device)[None, :] < frames[:, None]
        mean = c.masked_mean(h, valid)
        # Норма имеет конечную производную в нуле, в том числе при одном кадре.
        centered = (h - mean[:, None]).masked_fill(~valid[:, :, None], 0)
        std = torch.linalg.vector_norm(centered, dim=1) / frames.float().sqrt()[:, None]
        return self.head(torch.cat([mean, std], 1)).flatten().float()


def counts(model):
    sizes = [
        sum(p.numel() for p in b.parameters()) for b in model.encoder.encoder.layers
    ]
    total = sum(p.numel() for p in model.parameters())
    head = sum(p.numel() for p in model.head.parameters())
    return pd.DataFrame(
        [
            {"layers": n, "trainable": (head + sum(sizes[-n:])) if n else 0}
            for n in (0, 2, 4, 6)
        ]
    ).assign(frozen=lambda d: total - d.trainable)


def initialize(base, cfg):
    from transformers import Wav2Vec2Model

    head, _ = source.checkpoint(
        base / "training_combined_v1/runs/combined_frozen_v1/full/C"
    )
    encoder = Wav2Vec2Model.from_pretrained(c.MODEL_ID, revision=c.REV)
    check(source.encoder_digest(encoder) == source.ENCODER, "Изменены веса XLS-R")
    return Detector(encoder, head, cfg)


def prepare(base, pilot):
    d, short = c.manifests(base / "combined_dataset_v1/runs" / c.RUN, pilot)
    c.restore(base)
    data = c.arad_bytes(set(d.loc[d.dataset == "ArAD", "audio_path"]))
    return d, short, data


def loader(rows, data, cfg, epoch=0, offset=0):
    return DataLoader(
        Audio(rows, data, cfg, epoch, offset),
        batch_size=cfg.batch,
        num_workers=cfg.workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(cfg.seed + epoch),
    )


def forward(model, batch, device, amp):
    x, n, y = (a.to(device, non_blocking=True) for a in batch)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        logits = model(x, n)
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, y.float(), reduction="none"
    )
    return logits, loss


def smoke(model, batch, device):
    """Проверка без обновления весов."""
    model.zero_grad(set_to_none=True)
    logits, loss = forward(model.train(), batch, device, False)
    check(torch.isfinite(logits).all(), "Нечисловой выход")
    if any(p.requires_grad for p in model.parameters()):
        loss.mean().backward()
        for name, p in model.named_parameters():
            check((p.grad is not None) == p.requires_grad, name)
            if p.grad is not None:
                check(torch.isfinite(p.grad).all(), name)
        for block in [model.head, *model.encoder.encoder.layers]:
            if any(p.requires_grad for p in block.parameters()):
                check(
                    any(p.grad.abs().max() > 0 for p in block.parameters()),
                    "Нулевые градиенты",
                )
    model.zero_grad(set_to_none=True)
    model.eval()
    return loss.mean().item()


def scores(rows, probabilities, loss):
    metrics = c.metrics(rows, np.asarray(probabilities))
    y, p = aggregate_source_scores(
        rows.sample_id.tolist(), rows.label_id.to_numpy(), probabilities
    )
    metrics["segment_loss"] = loss / len(rows)
    metrics["file_loss"] = float(
        nn.functional.binary_cross_entropy(
            torch.tensor(p, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
        )
    )
    return metrics


@torch.no_grad()
def validate(model, rows, data, cfg, device):
    model.eval()
    probs = []
    total = 0.0
    for batch in tqdm(loader(rows, data, cfg), desc="Validation", leave=False):
        logits, loss = forward(model, batch, device, False)
        total += loss.sum().item()
        probs.extend(logits.sigmoid().cpu().tolist())
    return scores(rows, probs, total)


def delta(model):
    return {
        k: v.detach().cpu().clone()
        for k, v in model.named_parameters()
        if v.requires_grad
    }


def apply_delta(model, state):
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    check(params.keys() == state.keys(), "Неверные слои checkpoint")
    with torch.no_grad():
        for name, p in params.items():
            t = state[name]
            check(
                p.shape == t.shape and p.dtype == t.dtype and torch.isfinite(t).all(),
                name,
            )
            p.copy_(t)


def publish(root, name, obj):
    """Два чередующихся слота Resume, единственный снимок лучшей модели."""
    path = root / (name + ".pth")
    digest = c.save_tensor(path, obj)
    c.write_json(
        root / (name + ".json"),
        {"sha256": digest, "epoch": obj["epoch"], "step": obj["step"]},
    )
    return digest


def read(root, name):
    meta = json.loads((root / (name + ".json")).read_text())
    obj = c.checked(root / (name + ".pth"), meta["sha256"])
    check(
        (meta["epoch"], meta["step"]) == (obj["epoch"], obj["step"]), "Номер checkpoint"
    )
    return obj


def latest(root):
    states = []
    for name in ("last0", "last1"):
        if (root / (name + ".json")).exists():
            try:
                states.append(read(root, name))
            except (OSError, ValueError, KeyError) as exc:
                print("Неполный слот", name, exc)
    if not states and (
        (root / "history.json").exists() or (root / "best.pth").exists()
    ):
        raise ValueError("Не найден проверенный checkpoint")
    if not states and any(root.glob("last*.json")):
        raise ValueError("Повреждены оба слота")
    return max(states, key=lambda x: x["serial"], default=None)


def best_model(base, root):
    state = read(root, "best")
    check(
        state["identity"]["encoder"] == source.ENCODER
        and state["identity"]["head"] == source.HEAD,
        "Другой исходный checkpoint",
    )
    model = initialize(base, Config(**state["identity"]["settings"]))
    apply_delta(model, state["weights"])
    return model.eval().requires_grad_(False)


def optimize(model, cfg, steps):
    opt = torch.optim.AdamW(
        [
            {
                "params": [p for p in model.encoder.parameters() if p.requires_grad],
                "lr": cfg.encoder_lr,
            },
            {"params": model.head.parameters(), "lr": cfg.head_lr},
        ],
        weight_decay=cfg.decay,
    )
    warm = round(steps * cfg.warmup)

    def factor(i):
        return (
            (i + 1) / warm if i < warm else max(0.0, (steps - i) / max(1, steps - warm))
        )

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, factor)


def verify_frozen(baseline):
    """Контроль №25 по файлам каждого корпуса до обновления весов."""
    expected = {
        "RuASD": [[928, 44], [30, 1151]],
        "ArAD": [[345, 63], [133, 2588]],
    }
    check(
        abs(baseline["criterion"] - 0.9661848692935812) < 1e-6
        and all(baseline["files"][k]["confusion"] == v for k, v in expected.items()),
        "Исходная C не воспроизведена. Проверьте validation и версию кода.",
    )


def run(model, d, data, cfg, root, commit, device):
    """Запускать на свежей копии C. Один шаг соответствует накопленному батчу."""
    root.mkdir(parents=True, exist_ok=True)
    train = d[d.split == "train"]
    valid = d[d.split == "validation"]
    check(
        len(train) + len(valid) == len(d)
        and set(train.sample_id).isdisjoint(valid.sample_id),
        "Разбиение",
    )
    ident = {
        "settings": asdict(cfg),
        "encoder": source.ENCODER,
        "head": source.HEAD,
        "manifest": c.COMPLETE,
        "ids": c.key(d.segment_id.tolist()),
        "commit": commit,
        "protocol": c.PROTOCOL,
    }
    prior = latest(root)
    if prior:
        check(
            prior["identity"] == ident,
            "Изменены параметры или код. Задайте другой RUN_ID",
        )
    initial = root / "initial.json"
    if initial.exists():
        start = json.loads(initial.read_text())
        check(start["identity"] == ident, "Другой RUN_ID")
        baseline = start["baseline"]
        if len(valid) == 9610:
            verify_frozen(baseline)
    else:
        baseline = validate(model, valid, data, cfg, device)
        if len(valid) == 9610:
            verify_frozen(baseline)
        c.write_json(initial, {"identity": ident, "baseline": baseline})
    print("Frozen, F1", baseline["criterion"])
    if not cfg.layers:
        return []
    effective = cfg.batch * cfg.accumulation
    steps = math.ceil(len(train) / effective)
    opt, scheduler = optimize(model, cfg, steps * cfg.epochs)
    amp = cfg.fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    serial = 0
    best = 0
    if prior:
        apply_delta(model, prior["weights"])
        opt.load_state_dict(prior["optimizer"])
        scheduler.load_state_dict(prior["scheduler"])
        scaler.load_state_dict(prior["scaler"])
        history = prior["history"]
        serial = prior["serial"]
        best = prior["best"]
        check(
            len(history) == prior["epoch"] - int(prior["step"] > 0), "Неполная история"
        )
        check(
            best
            == (
                1 + int(np.argmax([h["validation"]["criterion"] for h in history]))
                if history
                else 0
            ),
            "История лучшей эпохи",
        )
        print("Resume", prior["epoch"], prior["step"])

    def save(step, partial):
        nonlocal serial
        serial += 1
        obj = {
            "identity": ident,
            "epoch": epoch,
            "step": step,
            "serial": serial,
            "weights": delta(model),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
            "best": best,
            "partial": partial,
        }
        publish(root, "last" + str(serial % 2), obj)

    def snapshot(e):
        publish(
            root,
            "best",
            {
                "identity": ident,
                "epoch": e,
                "step": 0,
                "weights": delta(model),
                "metrics": history[e - 1]["validation"],
            },
        )

    if best:
        if best == len(history) and prior["step"] == 0:
            try:
                previous_best = read(root, "best")
                if previous_best["epoch"] != best:
                    snapshot(best)
            except (ValueError, OSError, KeyError):
                snapshot(best)
        saved = read(root, "best")
        check(
            saved["identity"] == ident
            and saved["epoch"] == best
            and saved["metrics"] == history[best - 1]["validation"],
            "Снимок не соответствует истории",
        )
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        if best and epoch - 1 - best >= cfg.patience:
            break
        start_time = time.monotonic()
        generator = torch.Generator().manual_seed(cfg.seed + epoch)
        ids = torch.multinomial(
            torch.tensor(train.sampling_weight.tolist(), dtype=torch.double),
            len(train),
            replacement=True,
            generator=generator,
        )
        sampled = train.iloc[ids.tolist()]
        partial = prior["partial"] if prior and prior["epoch"] == epoch else None
        probs, total, elapsed = partial or ([], 0.0, 0.0)
        offset = len(probs)
        check(offset % effective == 0, "Смещение Resume")
        model.train()
        batches = iter(loader(sampled.iloc[offset:], data, cfg, epoch, offset))
        for step in tqdm(
            range(offset // effective, steps),
            desc=f"FT{cfg.layers} {epoch}/{cfg.epochs}",
        ):
            torch.manual_seed(cfg.seed + epoch * steps + step)
            size = min(effective, len(train) - step * effective)
            packets = [next(batches) for _ in range(math.ceil(size / cfg.batch))]
            for attempt in range(10):
                opt.zero_grad(set_to_none=True)
                logits_group = []
                losses = []
                for packet in packets:
                    logits, loss = forward(model, packet, device, amp)
                    scaler.scale(loss.sum() / size).backward()
                    logits_group.append(logits.detach())
                    losses.append(loss.detach())
                scaler.unscale_(opt)
                norm = nn.utils.clip_grad_norm_(
                    model.parameters(), cfg.clip, error_if_nonfinite=not amp
                )
                if not torch.isfinite(torch.cat(losses)).all():
                    raise FloatingPointError(
                        "Loss не конечен. Отключите FP16 в новом запуске"
                    )
                if torch.isfinite(norm):
                    scaler.step(opt)
                    scaler.update()
                    break
                # Не менять веса или моменты AdamW даже при переполнении только общей нормы.
                scaler.update(new_scale=scaler.get_scale() * 0.5)
                print("Повтор шага FP16", step, scaler.get_scale())
            else:
                raise FloatingPointError("Градиенты не конечны")
            scheduler.step()
            probs.extend(torch.cat(logits_group).sigmoid().cpu().tolist())
            total += torch.cat(losses).sum().item()
            if (step + 1) % cfg.save_steps == 0 and step + 1 < steps:
                save(step + 1, (probs, total, elapsed + time.monotonic() - start_time))
        del batches, packets
        tr = scores(sampled, probs, total)
        val = validate(model, valid, data, cfg, device)
        duration = elapsed + time.monotonic() - start_time
        history.append(
            {
                "epoch": epoch,
                "train": tr,
                "validation": val,
                "seconds": duration,
                "delta_f1": val["criterion"] - baseline["criterion"],
                "gpu_mib": torch.cuda.max_memory_allocated() / 2**20
                if device.type == "cuda"
                else 0,
            }
        )
        if not best or val["criterion"] > history[best - 1]["validation"]["criterion"]:
            best = epoch
        save(0, None)
        if best == epoch:
            snapshot(epoch)
        c.write_json(root / "history.json", history)
        print(
            "Эпоха",
            epoch,
            "сек",
            round(duration, 1),
            "loss",
            tr["segment_loss"],
            val["segment_loss"],
            "Score",
            val["criterion"],
            "лучший",
            best,
        )
    c.write_json(root / "history.json", history)
    return history
