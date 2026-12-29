"""CPU vector diffraction for a square +532 nm near-field plane.

measure(xy, spec, phase, amplitude) accepts unilluminated complex Ex, Ey in
[component, y, x] order. Distances are in micrometres and phase is in radians.
The float32 intensity image is centred on the optical axis, not the target.
"""
import math
import numpy as np
from scipy.fft import fft2, ifft2, next_fast_len

DX = 0.0418
WAVELENGTH = 1.0618
WAIST = 86.0
GAP = 0.532


def _grid(size, x_target, y_target):
    required = math.ceil(max(abs(x_target) + 5.0, abs(y_target) + 4.0) / DX)
    if size == 610:
        half, length = 840, 2400
        if required > half:
            raise ValueError("The requested target ROI exceeds the fixed 61-cell field of view")
    else:
        half = max(720, required + 2)
        length = 2 * next_fast_len(max(900, half + size // 2 + 1))
    # For both axes every source-to-output displacement must fit inside one
    # signed period, including the half-pixel offset of an even source grid.
    if half + (size - 1) / 2 >= length / 2:
        raise ValueError("FFT period too short for a wrap-free output window")
    return half, length


def _offset(line, index):
    if index == 0 or index == len(line) - 1:
        return 0.0
    a, b, c = line[index - 1:index + 2]
    denom = a - 2 * b + c
    return float(0.5 * (a - c) / denom) if denom < 0 else 0.0


def _fwhm(line, index):
    half = line[index] / 2
    left = np.flatnonzero(line[:index] < half)
    right = np.flatnonzero(line[index + 1:] < half)
    if not len(left) or not len(right):
        return None
    j, k = left[-1], index + 1 + right[0]
    x0 = j + (half - line[j]) / (line[j + 1] - line[j])
    x1 = k - (half - line[k]) / (line[k - 1] - line[k])
    return float((x1 - x0) * DX)


def measure(xy, spec, phase, amplitude):
    """Return (full-window global peak statistics, sum of the three |E|² maps).

    spec['x_um'], spec['y_um'], spec['z_um'] refer to the design focus relative
    to the pillar-top centre. The returned angle is the polar angle from +z.
    Both image axes are (arange(2*axis_half_pixels+1)-axis_half_pixels)*dx_um.
    """
    xy = np.asarray(xy)
    if (xy.ndim != 3 or xy.shape[0] != 2 or xy.shape[1] != xy.shape[2]
            or xy.shape[1] == 0 or xy.shape[1] % 10 or not np.iscomplexobj(xy)
            or not np.isfinite(xy).all()):
        raise ValueError("Expected finite complex Ex,Ey with shape (2,10*n,10*n)")
    size = xy.shape[-1]
    tx, ty, tz = (float(spec[k]) for k in ("x_um", "y_um", "z_um"))
    phase, amplitude = float(phase), float(amplitude)
    if not np.isfinite([tx, ty, tz, phase, amplitude]).all() or tz <= GAP or amplitude <= 0:
        raise ValueError("Expected finite coordinates, z_um > 0.532 and positive source amplitude")
    half, length = _grid(size, tx, ty)
    z = tz - GAP
    u = (np.arange(size) - (size - 1) / 2) * DX
    gain = amplitude * np.exp(-(u[:, None]**2 + u[None, :]**2) / WAIST**2 + 1j * phase)
    ix = (np.arange(length) - length // 2 + (size - 1) / 2 + length / 2) % length - length / 2
    a = ix * DX
    r = np.sqrt(z**2 + a[:, None]**2 + a[None, :]**2)
    k = 2 * np.pi / WAVELENGTH
    kernel = -2 * z * np.exp(1j * k * r) * (1j * k - 1 / r) / (4 * np.pi * r**2) * DX**2
    del r
    sl = slice(length // 2 - half, length // 2 + half + 1)

    def fft(v):
        return fft2(v, s=(length, length), workers=4)

    def intensity(spectrum):
        return np.abs(ifft2(spectrum, workers=4)[sl, sl])**2

    X, Y = (fft(channel * gain) for channel in xy)
    A = fft(kernel)
    image = intensity(A * X)
    image += intensity(A * Y)
    del A
    zz = fft(kernel * (-a[None, :] / z)) * X
    zz += fft(kernel * (-a[:, None] / z)) * Y
    image += intensity(zz)
    i, j = np.unravel_index(image.argmax(), image.shape)
    px = (j - half + _offset(image[i, :], j)) * DX
    py = (i - half + _offset(image[:, j], i)) * DX
    stats = dict(
        x_um=float(px), y_um=float(py),
        angle_deg=math.degrees(math.atan2(math.hypot(px, py), tz)),
        peak_grid=float(image[i, j]), dist_to_design_um=math.hypot(px - tx, py - ty),
        axis_half_pixels=half, dx_um=DX,
        x_grid_um=float((j - half) * DX), y_grid_um=float((i - half) * DX),
        peak_at_boundary=bool(i in (0, 2 * half) or j in (0, 2 * half)),
        Ix_FWHM_um=_fwhm(image[i, :], j), Iy_FWHM_um=_fwhm(image[:, j], i),
        axis_I=float(image[half, half]),
    )
    return stats, image.astype(np.float32)

