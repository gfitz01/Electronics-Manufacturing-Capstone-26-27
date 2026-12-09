"""Training-time changes that make clean photos look like the live camera.

The models learned from sharp studio photos. Through the phone, a printed
part arrives smaller (about 140 px, then blown up to 224), blurrier, washed
out, slightly stretched, and covered in print grain -- which the models read
as "spot". These random changes, applied to TRAINING images only, teach them
that none of that is a defect.

    run.py ... augment camera               good vs bad
    train_defect_types.py ... --camera-aug  defect types
    apply_defect_types.py ... --camera-aug
"""
import random

from PIL import Image, ImageEnhance, ImageFilter


class AspectJitter:
    """Squash or stretch one axis a little, as a tilted or mis-scaled feed does."""

    def __init__(self, p=0.4, low=0.87, high=1.15):
        self.p, self.low, self.high = p, low, high

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        w, h = im.size
        r = random.uniform(self.low, self.high)
        horizontal = random.random() < 0.5
        nw, nh = (max(1, round(w * r)), h) if horizontal else (w, max(1, round(h * r)))
        squashed = im.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new(im.mode, (w, h), im.getpixel((0, 0)))
        x, y = (w - nw) // 2, (h - nh) // 2
        if nw > w or nh > h:      # stretched past the frame: keep the middle
            left, top = max(0, -x), max(0, -y)
            squashed = squashed.crop((left, top, left + min(w, nw), top + min(h, nh)))
            x, y = max(0, x), max(0, y)
        canvas.paste(squashed, (x, y))
        return canvas


class RandomDownscale:
    """Throw away detail the way a small camera crop does, then scale back up."""

    def __init__(self, p=0.6, low=64, high=180):
        self.p, self.low, self.high = p, low, high

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        w, h = im.size
        s = random.randint(self.low, self.high)
        if s >= min(w, h):
            return im
        return im.resize((s, s), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class RandomBlur:
    """Out of focus, or moving."""

    def __init__(self, p=0.5, low=0.3, high=1.6):
        self.p, self.low, self.high = p, low, high

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        return im.filter(ImageFilter.GaussianBlur(random.uniform(self.low, self.high)))


class Washout:
    """A bright, low-contrast print under room light."""

    def __init__(self, p=0.6, contrast=(0.45, 0.95), brightness=(0.85, 1.3)):
        self.p, self.contrast, self.brightness = p, contrast, brightness

    def __call__(self, im):
        if random.random() >= self.p:
            return im
        im = ImageEnhance.Contrast(im).enhance(random.uniform(*self.contrast))
        return ImageEnhance.Brightness(im).enhance(random.uniform(*self.brightness))


class PrintGrain:
    """Printer dots and paper texture: fine noise on the tensor (after ToTensor)."""

    def __init__(self, p=0.4, low=0.005, high=0.025):
        self.p, self.low, self.high = p, low, high

    def __call__(self, x):
        if random.random() >= self.p:
            return x
        import torch
        noise = torch.randn(1, *x.shape[1:]) * random.uniform(self.low, self.high)
        return (x + noise).clamp(0, 1)


def camera_pil():
    """The image-space steps, to go after flips/rotation and before ToTensor."""
    return [AspectJitter(), RandomDownscale(), RandomBlur(), Washout()]


DESCRIPTION = [
    "AspectJitter(p=0.4, 0.87-1.15)",
    "RandomDownscale(p=0.6, 64-180 px)",
    "RandomBlur(p=0.5, sigma 0.3-1.6)",
    "Washout(p=0.6, contrast 0.45-0.95, brightness 0.85-1.3)",
    "PrintGrain(p=0.4, noise 0.005-0.025)",
]
