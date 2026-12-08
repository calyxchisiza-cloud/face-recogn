import cv2
import numpy as np


def make_image(identity: int, count: int = 1, *, flag: int = 0, dark: bool = False, size: int = 240) -> bytes:
    """Build a PNG whose corner pixels tell the fake analyzer what to do.

    Pixel (0, 0) is the identity, (0, 1) is the face count, and (0, 2) is a flag.
    All three channels are set to the same value so JPEG/PNG channel order cannot
    change the marker. The rest of the image is a checkerboard so the quality
    gate sees a sharp, normally lit face.
    """
    if dark:
        image = np.zeros((size, size, 3), dtype=np.uint8)
    else:
        image = np.zeros((size, size, 3), dtype=np.uint8)
        ys, xs = np.indices((size, size))
        band = ((xs // 6 + ys // 6) % 2).astype(np.uint8) * 50
        image[:, :, 0] = 110
        image[:, :, 1] = 100 + band
        image[:, :, 2] = 120
    image[0, 0] = np.uint8(identity)
    image[0, 1] = np.uint8(count)
    image[0, 2] = np.uint8(flag)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("could not encode the test image")
    return encoded.tobytes()
