import torch


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def sync(device):
    """Wait for queued work, so that wall-clock timings are real."""
    if device.type != "cpu":
        getattr(torch, device.type).synchronize()


def _needs_float16(device):
    """Older CUDA cards such as the T4 have no native bfloat16."""
    return device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)


def autocast(device):
    """Mixed precision on a GPU; plain float32 on a CPU."""
    dtype = torch.float16 if _needs_float16(device) else torch.bfloat16
    return torch.autocast(device.type, dtype=dtype, enabled=device.type != "cpu")


def make_scaler(device):
    """Loss scaling stops small float16 gradients from rounding to zero."""
    return torch.amp.GradScaler(device.type, enabled=_needs_float16(device))


def optimise(loss, opt, params, scaler):
    """One optimiser step with loss scaling and gradient clipping."""
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()


def save_grid(x, path, cols):
    from torchvision.utils import save_image
    save_image(x.float().cpu().clamp(-1, 1), path, nrow=cols, normalize=True,
               value_range=(-1, 1), padding=1)
