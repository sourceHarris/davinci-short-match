"""3D LUTs: make random looks for training, apply a LUT to images, save .cube files.

A 3D LUT is a cube of colours. For each input colour it stores the output colour,
so it can hold curves, saturation and colour mixing, not only lift/gamma/gain.
Here a LUT has the shape (3, 17, 17, 17): output RGB, then blue, green, red input.
"""

import math

import torch
from torch.nn.functional import grid_sample, interpolate

LUT_SIZE = 17


def identity_lut(device="cpu", size=LUT_SIZE):
    """The LUT that changes nothing: every colour maps to itself."""
    steps = torch.linspace(0, 1, size, device=device)
    blue, green, red = torch.meshgrid(steps, steps, steps, indexing="ij")
    return torch.stack([red, green, blue])


def apply_lut(images, luts):
    """Apply one LUT per image. images: (N, 3, H, W) with values 0-1, luts: (N, 3, S, S, S)."""
    # grid_sample mixes the 8 nearest LUT colours, the same way Resolve's trilinear mode does.
    position = images.permute(0, 2, 3, 1)[:, None] * 2 - 1
    return grid_sample(luts, position, align_corners=True, padding_mode="border")[:, :, 0]


def random_looks(count, device="cpu", generator=None):
    """Make random looks as LUTs, from very gentle to very strong: (count, 3, 17, 17, 17)."""

    def pick(low, high, channels=1):
        """Random values shaped (count, channels, 1, 1, 1)."""
        values = torch.rand(count, channels, 1, 1, 1, generator=generator, device=device)
        return low + (high - low) * values

    def sometimes(chance):
        """1 for some looks and 0 for the others, to switch an effect on or off."""
        return (pick(0, 1) < chance).float()

    strength = pick(0.1, 1)
    x = identity_lut(device).expand(count, -1, -1, -1, -1)

    # Colour mixing: each output channel takes a little from the other two.
    mix = pick(-0.15, 0.25, 9).view(count, 3, 3) * (strength * sometimes(0.6)).view(count, 1, 1)
    mix = mix * (1 - torch.eye(3, device=device))
    mix = mix + torch.diag_embed(1 - mix.sum(dim=2))
    x = torch.einsum("nij,njbgr->nibgr", mix, x)

    # Lift, gamma, gain: one shared amount (brightness) plus one per channel (colour).
    lift = strength * (pick(-0.08, 0.08) + pick(-0.07, 0.07, 3))
    gamma = torch.exp(strength * (pick(-0.35, 0.35) + pick(-0.25, 0.25, 3)))
    gain = torch.exp(strength * (pick(-0.35, 0.3) + pick(-0.25, 0.25, 3)))
    x = (gain * x + lift).clamp(min=1e-6) ** (1 / gamma)

    # Film-style curve: soft shadows and highlights, slightly different per channel.
    steep = pick(3, 6.5) + pick(-0.6, 0.6, 3)
    middle = pick(0.38, 0.55) + pick(-0.04, 0.04, 3)
    low, high = torch.sigmoid(-steep * middle), torch.sigmoid(steep * (1 - middle))
    curve = (torch.sigmoid(steep * (x - middle)) - low) / (high - low)
    x = torch.lerp(x, curve, strength * sometimes(0.6))

    # Faded blacks and softer whites, as on print film.
    fade = strength * sometimes(0.5)
    black = fade * (pick(0, 0.08) + pick(0, 0.04, 3))
    white = 1 - fade * (pick(0, 0.12) + pick(0, 0.1, 3))
    x = black + x * (white - black)

    # Split toning: one tint for the shadows and another for the highlights.
    light = x.mean(dim=1, keepdim=True).clamp(0, 1)
    tint = strength * sometimes(0.5)
    x = x + tint * (pick(-0.08, 0.08, 3) * (1 - light) ** 2 + pick(-0.08, 0.08, 3) * light**2)

    # Saturation and hue, with different changes for different hues (like hue curves).
    red, green, blue = x.unbind(dim=1)
    light = x.mean(dim=1)
    cx, cy = red - (green + blue) / 2, math.sqrt(3) / 2 * (green - blue)
    hue = torch.atan2(cy, cx)
    amount = strength[:, 0]
    saturation = torch.exp(amount * (
        pick(-0.7, 0.5)[:, 0] + pick(-0.25, 0.25)[:, 0] * torch.cos(hue + pick(0, 2 * math.pi)[:, 0])
        + pick(-0.2, 0.2)[:, 0] * torch.cos(2 * hue + pick(0, 2 * math.pi)[:, 0])))
    saturation = saturation * (1 - sometimes(0.03)[:, 0])  # a few black-and-white looks
    turn = amount * pick(-0.25, 0.25)[:, 0] * torch.cos(hue + pick(0, 2 * math.pi)[:, 0])
    cx, cy = (saturation * (cx * torch.cos(turn) - cy * torch.sin(turn)),
              saturation * (cx * torch.sin(turn) + cy * torch.cos(turn)))
    x = torch.stack([light + cx * 2 / 3,
                     light - cx / 3 + cy / math.sqrt(3),
                     light - cx / 3 - cy / math.sqrt(3)], dim=1)
    return x.clamp(0, 1)


def rgb_to_lab(images):
    """RGB (values 0-1, channels in dimension 1) -> Lab, where distance is close to what the eye sees."""
    linear = torch.where(images <= 0.04045, images / 12.92,
                         ((images.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4)
    to_xyz = images.new_tensor([[0.412453, 0.357580, 0.180423],
                                [0.212671, 0.715160, 0.072169],
                                [0.019334, 0.119193, 0.950227]])
    to_xyz = to_xyz / images.new_tensor([0.95047, 1.0, 1.08883])[:, None]
    xyz = torch.einsum("ij,nj...->ni...", to_xyz, linear)
    f = torch.where(xyz > 0.008856, xyz.clamp(min=0.008856) ** (1 / 3), 7.787 * xyz + 16 / 116)
    x, y, z = f.unbind(dim=1)
    return torch.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], dim=1)


def resize_lut(lut, size):
    """Change the LUT's size, for example 17 -> 33 for Resolve. 17 -> 33 loses nothing."""
    return interpolate(lut[None], size=(size, size, size), mode="trilinear", align_corners=True)[0]


def cube_text(lut, title="Shot match"):
    """The LUT as the text of a .cube file. Red changes fastest, as the format requires."""
    rows = lut.permute(1, 2, 3, 0).reshape(-1, 3).tolist()
    lines = [f'TITLE "{title}"', f"LUT_3D_SIZE {lut.shape[-1]}"]
    return "\n".join(lines + [f"{r:.6f} {g:.6f} {b:.6f}" for r, g, b in rows]) + "\n"
