import torch


def rgb_to_luma(x):
    return x[:, 0:1] * 0.299 + x[:, 1:2] * 0.587 + x[:, 2:3] * 0.114


def chroma_map(x, eps=1e-6):
    return x / (x.sum(dim=1, keepdim=True) + eps)


def total_variation_loss(x):
    return (
        torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
        + torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    )


def luminance_and_black_level_losses(fake_low, real_low=None):
    """
    Range-based luminance constraint for unpaired degradation learning.

    ``real_low`` provides a consistent loss interface across training stages.
    The constraint acts on ``fake_low`` statistics rather than matching an
    individual real-low batch.
    """
    fake_y = rgb_to_luma(fake_low)

    mean_y = fake_y.mean(dim=[1, 2, 3])
    std_y = fake_y.std(dim=[1, 2, 3])

    loss_mean_low = torch.relu(0.12 - mean_y).mean()
    loss_mean_high = torch.relu(mean_y - 0.32).mean()

    loss_std_low = torch.relu(0.06 - std_y).mean()
    loss_std_high = torch.relu(std_y - 0.22).mean()

    dark_ratio = (fake_y < 0.04).float().mean(dim=[1, 2, 3])
    loss_dark_ratio = torch.relu(dark_ratio - 0.25).mean()

    loss_lum = (
        loss_mean_low
        + 0.5 * loss_mean_high
        + 0.8 * loss_std_low
        + 0.3 * loss_std_high
        + 1.5 * loss_dark_ratio
    )

    loss_black = torch.relu(0.06 - fake_y).mean()

    return loss_lum, loss_black


def chromaticity_and_total_variation_losses(fake_low, norm_img):
    loss_chroma = torch.mean(torch.abs(chroma_map(fake_low) - chroma_map(norm_img)))
    loss_tv = total_variation_loss(fake_low)
    return loss_chroma, loss_tv
