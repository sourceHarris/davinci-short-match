"""Synthetic training data for shot matching."""

import torch


def apply_grade(image, params):
    """Apply lift, gamma and gain to an image, like primaries in Resolve.

    image:  RGB tensor with values 0-1, shape (3, H, W) or (batch, 3, H, W)
    params: 9 numbers, shape (9,) or (batch, 9), in this order:
            lift R, G, B, gamma R, G, B, gain R, G, B

    Per channel: out = clip((gain * x + lift) ^ (1 / gamma), 0, 1)
    """
    # Add two size-1 dimensions so each channel's number applies to every pixel.
    lift = params[..., 0:3, None, None]
    gamma = params[..., 3:6, None, None]
    gain = params[..., 6:9, None, None]

    # Clip negatives first: a negative number to a fractional power gives nan.
    x = (gain * image + lift).clamp(min=0)
    return (x ** (1 / gamma)).clamp(0, 1)
