"""Find the main colour of a cropped object and give it a name.

Steps:
1. Shrink the picture and cut off its edges (the edges are mostly background).
2. Group the remaining pixels into a few similar-colour groups (KMeans).
3. Take the biggest group and name its colour.

The name comes from hue (which colour), saturation (how strong) and
brightness. Greyish colours are named by brightness only (Black / Grey /
Silver / White). This works better for dim indoor photos than picking the
"closest" colour: a dark blue bottle is still blue by hue, not black.
"""

from __future__ import annotations

import colorsys

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

_RESIZE = 100            # the crop is shrunk to 100 x 100 pixels
_CENTRE_FRACTION = 0.8   # keep the middle 80% in each direction
_CLUSTERS = 3            # how many colour groups KMeans makes

# Below this saturation a colour counts as greyish (named by brightness only).
_GREY_SATURATION = 0.18
# (brightness upper limit, name) for greyish colours, darkest first.
_GREY_LEVELS = [(0.25, "Black"), (0.62, "Grey"), (0.85, "Silver"), (1.01, "White")]
# (hue upper limit in degrees, name) for real colours, going round the colour wheel.
_HUES = [(15, "Red"), (40, "Orange"), (70, "Yellow"), (170, "Green"), (260, "Blue"),
         (300, "Purple"), (345, "Pink"), (361, "Red")]


def nearest_palette_colour(rgb: tuple[float, float, float]) -> str:
    """Return the colour name for one ``(r, g, b)`` value (each 0-255)."""
    r, g, b = (float(v) / 255.0 for v in rgb)
    hue, saturation, brightness = colorsys.rgb_to_hsv(r, g, b)

    if brightness < 0.12:  # almost no light: black whatever the hue
        return "Black"
    if saturation < _GREY_SATURATION:
        return next(name for limit, name in _GREY_LEVELS if brightness < limit)

    name = next(name for limit, name in _HUES if hue * 360 < limit)
    # Dark orange / red is what people call brown; pale strong red is pink.
    if name in ("Orange", "Red") and brightness < 0.6 and saturation > 0.3:
        return "Brown" if name == "Orange" or brightness < 0.45 else name
    if name == "Red" and brightness > 0.8 and saturation < 0.5:
        return "Pink"
    return name


def dominant_colour(crop: Image.Image | np.ndarray) -> str:
    """Return the name of the main colour of ``crop`` (a PIL image or RGB array)."""
    image = crop if isinstance(crop, Image.Image) else Image.fromarray(np.asarray(crop))
    pixels = np.asarray(image.convert("RGB").resize((_RESIZE, _RESIZE)))

    # Cut off the border, then make a flat list of pixels.
    margin = int(round(_RESIZE * (1 - _CENTRE_FRACTION) / 2))
    centre = pixels[margin:_RESIZE - margin, margin:_RESIZE - margin]
    samples = centre.reshape(-1, 3).astype(np.float32)

    # A plain one-colour crop has fewer distinct colours than groups requested.
    n_clusters = min(_CLUSTERS, len(np.unique(samples, axis=0)))
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(samples)
    largest = int(np.bincount(kmeans.labels_).argmax())  # the group with most pixels
    return nearest_palette_colour(tuple(kmeans.cluster_centers_[largest]))
