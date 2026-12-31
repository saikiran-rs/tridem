"""Pictures in requests: data URLs -> RGB pixels, the token grid each one takes, and the file the engine reads them from.

The engine resizes and normalizes; this side only has to lay out the same grid.  Only data: URLs are read, so a request
can never make the server fetch something.
"""
import base64
import binascii
import io
import os
import struct
import tempfile

from PIL import Image, ImageOps

from .chat import BadRequest

Image.MAX_IMAGE_PIXELS = 64 << 20            # the engine's own limit per picture
MAX_SIDE, MAX_FILE, MAX_PICTURES = 16384, 250 << 20, 64


def grid(width: int, height: int, max_side: int, cell: int) -> tuple:
    """Columns and rows of tokens: the longest side capped at max_side, both sides rounded up to whole cells."""
    ratio = max(height / max_side, width / max_side)
    if ratio > 1.0:
        width, height = max(1, round(width / ratio)), max(1, round(height / ratio))
    return (width - 1) // cell + 1, (height - 1) // cell + 1


def load(ref, room: int = MAX_FILE) -> Image.Image:
    """room: the bytes its pixels may take.  Checked before they are unpacked: a tiny file can hold a huge picture."""
    if not isinstance(ref, str) or not ref.startswith("data:"):
        raise BadRequest("pictures must be sent as data: URLs (data:image/png;base64,...)")
    head, _, body = ref.partition(",")
    if not head.endswith(";base64"):
        raise BadRequest("pictures must be base64 data: URLs")
    try:
        raw = base64.b64decode("".join(body.split()), validate=True)
        im = Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "GIF", "BMP"))
        if max(im.size) > MAX_SIDE or im.size[0] * im.size[1] > Image.MAX_IMAGE_PIXELS:
            raise BadRequest("a picture is too large (%dx%d)" % im.size)
        if im.size[0] * im.size[1] * 3 > room:
            raise BadRequest("the pictures of one request are too large together (over %d MiB)" % (MAX_FILE >> 20), "request_too_large")
        im.load()
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:      # transparent pixels show as white
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        im = im.convert("RGB")
    except BadRequest:
        raise
    except (binascii.Error, OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
        raise BadRequest("a picture could not be read: %s" % e)
    return im


class PictureReader:
    """One request's pictures: the encoder's picture_grid callback."""
    def __init__(self, max_side: int, cell: int):
        self.max_side, self.cell, self.count, self.room = max_side, cell, 0, MAX_FILE

    def __call__(self, ref):
        self.count += 1
        if self.count > MAX_PICTURES:
            raise BadRequest("more than %d pictures in one request" % MAX_PICTURES)
        im = load(ref, self.room)
        self.room -= im.size[0] * im.size[1] * 3
        return (im, *grid(im.size[0], im.size[1], self.max_side, self.cell))


def write_file(pictures: list, folder: str) -> str:
    """The engine's picture file (engine/nc_picture.hpp): a list of every picture's first token and size, then the RGB bytes."""
    head = b"TRIDPIC1" + struct.pack("<I", len(pictures)) + b"".join(struct.pack("<3I", start, *im.size) for start, im in pictures)
    total = len(head) + sum(im.size[0] * im.size[1] * 3 for _, im in pictures)
    if total > MAX_FILE:
        raise BadRequest("the pictures of one request are too large together (%d MiB)" % (total >> 20), "request_too_large")
    fd, path = tempfile.mkstemp(suffix=".pictures", dir=folder)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(head)
            for _, im in pictures:
                f.write(im.tobytes())
    except OSError as e:
        os.unlink(path)
        raise BadRequest("no room for the pictures right now (%s); try again" % e.strerror, "request_too_large")
    return path
