import torch
import torch.nn.functional as F


def rgb_to_y(img):
    """
    RGB image to luma map.

    Args:
        img: [B, 3, H, W], range [0, 1]
    Returns:
        y: [B, 1, H, W]
    """
    r = img[:, 0:1, :, :]
    g = img[:, 1:2, :, :]
    b = img[:, 2:3, :, :]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return torch.clamp(y, 0.0, 1.0)


def highlight_protection_loss(input_img, output_img, bright_thr=0.70):
    """
    Protect originally bright regions from excessive changes.
    """
    y_in = rgb_to_y(input_img)

    bright_mask = (y_in - bright_thr) / (1.0 - bright_thr + 1e-6)
    bright_mask = torch.clamp(bright_mask, 0.0, 1.0)

    return torch.mean(torch.abs(output_img - input_img) * bright_mask)


def overexposure_suppression_loss(output_img, white_thr=0.92):
    """
    Penalize output regions whose luma exceeds white_thr.
    """
    y_out = rgb_to_y(output_img)
    return torch.mean(F.relu(y_out - white_thr))


def luminance_gain_loss(input_img, output_img, max_gain=2.5, max_delta=0.25):
    """
    Limit excessive brightness gain relative to the input image.
    """
    y_in = rgb_to_y(input_img)
    y_out = rgb_to_y(output_img)

    y_cap = y_in * max_gain + max_delta
    y_cap = torch.clamp(y_cap, 0.0, 0.95)

    return torch.mean(F.relu(y_out - y_cap))


def exposure_regularization_loss(
    input_img,
    output_img,
    bright_thr=0.70,
    white_thr=0.92,
    max_gain=2.5,
    max_delta=0.25,
    lambda_highlight=1.0,
    lambda_over=2.0,
    lambda_gain=1.0,
):
    loss_highlight = highlight_protection_loss(
        input_img,
        output_img,
        bright_thr=bright_thr,
    )

    loss_over = overexposure_suppression_loss(
        output_img,
        white_thr=white_thr,
    )

    loss_gain = luminance_gain_loss(
        input_img,
        output_img,
        max_gain=max_gain,
        max_delta=max_delta,
    )

    loss_total = (
        lambda_highlight * loss_highlight
        + lambda_over * loss_over
        + lambda_gain * loss_gain
    )

    loss_dict = {
        "loss_highlight": loss_highlight,
        "loss_over": loss_over,
        "loss_gain": loss_gain,
        "loss_exposure_reg": loss_total,
    }

    return loss_total, loss_dict
