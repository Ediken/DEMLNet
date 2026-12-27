import random
import numpy as np
import torch


def set_seed(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_device(gpu_id):
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    return device


def repeat_loader(loader):
    """Yield batches indefinitely without caching DataLoader contents."""
    while True:
        yield from loader


def set_requires_grad(net, flag):
    for p in net.parameters():
        p.requires_grad = flag


def unpack_swen_output(e_out):
    """
    S-WEN returns:
        final, M_LL, x_s1, snr
    """
    if isinstance(e_out, (tuple, list)):
        final = e_out[0]
        x_s1 = e_out[2] if len(e_out) > 2 else None
        return final, x_s1
    return e_out, None


def extract_state_dict(ckpt, preferred_key=None):
    if isinstance(ckpt, dict):
        if preferred_key is not None and preferred_key in ckpt:
            state = ckpt[preferred_key]
        elif "params" in ckpt:
            state = ckpt["params"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model" in ckpt:
            state = ckpt["model"]
        else:
            state = ckpt
    else:
        state = ckpt

    return {k.replace("module.", ""): v for k, v in state.items()}


def load_model_weight(model, weight_path, device, name="model", preferred_key=None, strict=False):
    if not weight_path:
        print(f"[{name}] No weight provided.")
        return

    ckpt = torch.load(weight_path, map_location=device, weights_only=True)
    state = extract_state_dict(ckpt, preferred_key=preferred_key)
    missing, unexpected = model.load_state_dict(state, strict=strict)

    print(f"[{name}] Loaded: {weight_path}")
    print(f"[{name}] Missing keys: {len(missing)}")
    print(f"[{name}] Unexpected keys: {len(unexpected)}")


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0
        self.avg = 0.0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def save_checkpoint(save_dir, name, epoch, global_step, **kwargs):
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
    }
    ckpt.update(kwargs)
    torch.save(ckpt, save_dir / name)
