#!/usr/bin/env python3
"""Pictures from the server's file to the vision tower's input, compared with Mistral's own library.
   pip install numpy pillow opencv-python-headless mistral-common==2.0.0rc1;  python tests/check_pictures.py ./picture_check [PICTURES] [SEED]
   (picture_check: see tests/picture_check.cpp)"""
import os, random, subprocess, sys, tempfile
import numpy as np
from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs, transform_image
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from tridem_server import pictures

LONGEST, PATCH, MERGE = 1540, 14, 2
CELL = PATCH * MERGE
CLOSE = 0.016      # OpenCV leaves out overlaps under 1/1000 pixel: up to four of them, each worth up to 1/1000 of the range (3.9)
reference = ImageEncoder(ImageConfig(image_patch_size=PATCH, max_image_size=LONGEST, spatial_merge_size=MERGE), SpecialImageIDs(img=10, img_break=12, img_end=13))
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1)


def size(i: int) -> tuple:
    first = [(1, 1), (28, 28), (29, 28), (1540, 1540), (1541, 1540), (1560, 1000), (1000, 1560), (1600, 900), (3000, 20), (20, 3000), (16384, 1), (1, 16384), (4000, 3000), (1539, 2)]
    if i < len(first):
        return first[i]
    top = rng.choice([40, 400, 1540, 1700, 4000])
    return rng.randint(1, top), rng.randint(1, top)


def picture(w: int, h: int) -> Image.Image:          # noise, smooth colours or hard edges
    kind, r = rng.randrange(3), np.random.default_rng(rng.getrandbits(32))
    if kind == 0:
        a = r.integers(0, 256, (h, w, 3))
    else:
        y, x = np.mgrid[0:h, 0:w]
        a = np.stack([127.5 + 127.5 * np.sin(x * r.uniform(.001, .3) + y * r.uniform(.001, .3) + c) for c in range(3)], -1)
        a = a if kind == 1 else (a > 127) * 255
    return Image.fromarray(a.astype(np.uint8), "RGB")


def on_border(old: int, new: int) -> np.ndarray:
    """New pixels that start exactly on the border of an old one.  When a side grows, OpenCV works these out in floating point
    and may land in the old pixel before it; the engine counts in whole numbers.  They are compared with that slip allowed."""
    n = np.arange(new)
    return (n > 0) & (n * old % new == 0)


def main():
    count, worst, grids, where, slips = int(sys.argv[2]) if len(sys.argv) > 2 else 200, 0.0, 0, None, 0
    for i in range(0, count, 5):
        batch = [(rng.randrange(1 << 18), picture(*size(k))) for k in range(i, min(i + 5, count))]
        path = pictures.write_file(batch, tempfile.gettempdir())
        try:
            out = subprocess.run([sys.argv[1], path, str(LONGEST), str(CELL), str(PATCH)], stdout=subprocess.PIPE, check=True).stdout
        finally:
            os.unlink(path)
        at = 0
        for start, im in batch:
            got_start, w, h = np.frombuffer(out, "<u4", 3, at); at += 12
            columns, rows = reference._image_to_num_tokens(im)
            grids += (got_start, w, h) != (start, columns * CELL, rows * CELL) or pictures.grid(*im.size, LONGEST, CELL) != (columns, rows)
            got = np.frombuffer(out, "<f4", int(w) * int(h) * 3, at); at += got.nbytes
            got = got.reshape(h // PATCH, w // PATCH, 3, PATCH, PATCH).transpose(2, 0, 3, 1, 4).reshape(3, h, w)      # [3][h][w]
            off = np.abs(got - transform_image(im, (columns * CELL, rows * CELL))).max(0)
            if w > im.size[0] or h > im.size[1]:
                border = on_border(im.size[1], h)[:, None] | on_border(im.size[0], w)[None, :]
                slips += bool((off[border] > CLOSE).any()); off = np.where(border, 0, off)
            off = float(off.max())
            if off > worst:
                worst, where = off, (im.size, (int(w), int(h)))
        assert at == len(out)
    print("%d pictures: wrong sizes or places %d, largest difference of a pixel %.6f (the range is about 4) at %s; OpenCV slipped on a border in %d" % (count, grids, worst, where, slips))
    sys.exit(grids > 0 or worst > CLOSE)


main()
