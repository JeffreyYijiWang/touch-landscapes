"""Pressure-only subset of Sensel-Morph-Liberation, MIT; see vendor/sensel/LICENSE.
Pinned source: JeffreyYijiWang/Sensel-Morph-Liberation 486b2804ec51c7cab3da2f648e4f40588ac5f1e3.
Extracted unchanged functions; omitted CLI, contact/label/image/network features.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

class DecodeError(Exception):
    """Raised when a pressure stream does not exactly fill a candidate grid."""

@dataclass
class Grid:
    name: str
    cols: int
    rows: int
    x_scale: int
    y_scale: int

    @property
    def cells(self) -> int:
        return self.cols * self.rows

@dataclass
class DecodedFrame:
    grid: Grid
    base: int
    values: list[int]
    bytes_used: int
    varints: int
    zero_runs: int
    nonzero_values: int

def read_varint(data: bytes, pos: int) -> tuple[int, int]:
    """Read the Morph's one- or two-byte unsigned varint."""
    if pos >= len(data):
        raise DecodeError("unexpected end of stream while reading varint")
    first = data[pos]
    pos += 1
    if first & 0x80:
        if pos >= len(data):
            raise DecodeError("truncated two-byte varint")
        second = data[pos]
        pos += 1
        return ((second << 7) | (first & 0x7F)), pos
    return first, pos

def decode_body(data: bytes, grid: Grid, require_all: bool = True) -> DecodedFrame:
    """Decode one pressure stream into the compressed source grid.

    The stream alternates between runs of zero pressure and nonzero deltas from
    a per-frame base value. Interpolation to 185x105 happens later.
    """
    pos = 0
    base, pos = read_varint(data, pos)
    values: list[int] = []
    zero_mode = True
    varints = 1
    zero_runs = 0
    nonzero_values = 0

    while len(values) < grid.cells:
        code, pos = read_varint(data, pos)
        varints += 1

        if zero_mode:
            if len(values) + code > grid.cells:
                raise DecodeError(
                    f"zero run overflows grid: emitted={len(values)} run={code} cells={grid.cells}"
                )
            values.extend([0] * code)
            zero_runs += 1
            zero_mode = False
            continue

        if code == 0:
            zero_mode = True
            continue

        values.append(base + code)
        nonzero_values += 1

    if require_all and pos != len(data):
        raise DecodeError(f"trailing bytes: used={pos} total={len(data)}")

    return DecodedFrame(
        grid=grid,
        base=base,
        values=values,
        bytes_used=pos,
        varints=varints,
        zero_runs=zero_runs,
        nonzero_values=nonzero_values,
    )

def sensel_kernel_weight(center: float, t: float) -> float:
    """Approximate the DLL's 0.001-step normalized kernel integral."""

    numerator = 0.0
    denominator = 0.0
    for i in range(3001):
        sample = -1.0 + i * 0.001

        distance = abs(center - sample)
        basis = 0.0 if distance >= 1.0 else 1.0 - distance

        delta2 = (t - sample) * (t - sample)
        kernel = 0.0 if delta2 >= 1.0 else (1.0 - delta2) * (1.0 - delta2)

        numerator += kernel * basis
        denominator += kernel

    return numerator / denominator if denominator else 0.0

@lru_cache(maxsize=None)
def interpolation_weights(scale: int) -> tuple[tuple[float, float, float, float], ...]:
    """Return the recovered four-tap Sensel interpolation weights."""
    if scale <= 0:
        raise ValueError(f"invalid interpolation scale {scale}")

    weights = []
    for step in range(scale + 1):
        t = step / scale
        raw = [
            sensel_kernel_weight(-1.0, t),
            sensel_kernel_weight(0.0, t),
            sensel_kernel_weight(1.0, t),
            sensel_kernel_weight(2.0, t),
        ]
        total = sum(raw)
        weights.append(tuple(value / total for value in raw))
    return tuple(weights)

@lru_cache(maxsize=None)
def interpolation_plan(cols: int, rows: int, x_scale: int, y_scale: int) -> tuple[np.ndarray, np.ndarray]:
    """Build cached separable interpolation matrices for a compressed grid."""
    out_cols = (cols - 1) * x_scale + 1
    out_rows = (rows - 1) * y_scale + 1
    x_weights = interpolation_weights(x_scale)
    y_weights = interpolation_weights(y_scale)

    x_matrix = np.zeros((out_cols, cols), dtype=np.float64)
    for x_segment in range(cols - 1):
        x_count = x_scale + 1 if x_segment == cols - 2 else x_scale
        for x_step in range(x_count):
            out_x = x_segment * x_scale + x_step
            for kx, wx_value in enumerate(x_weights[x_step]):
                src_x = x_segment + kx - 1
                if wx_value and 0 <= src_x < cols:
                    x_matrix[out_x, src_x] = wx_value

    y_matrix = np.zeros((out_rows, rows), dtype=np.float64)
    for y_segment in range(rows - 1):
        y_count = y_scale + 1 if y_segment == rows - 2 else y_scale
        for y_step in range(y_count):
            out_y = y_segment * y_scale + y_step
            for ky, wy_value in enumerate(y_weights[y_step]):
                src_y = y_segment + ky - 1
                if wy_value and 0 <= src_y < rows:
                    y_matrix[out_y, src_y] = wy_value

    return x_matrix, y_matrix

def expand_pressure_scaled_numpy(decoded: DecodedFrame, force_scale: float = 1.0) -> tuple[list[float], int, int]:
    """Expand pressure with the same separable SDK kernel using NumPy."""

    grid = decoded.grid
    x_matrix, y_matrix = interpolation_plan(grid.cols, grid.rows, grid.x_scale, grid.y_scale)
    source = np.asarray(decoded.values, dtype=np.float64).reshape((grid.rows, grid.cols))
    if force_scale != 1.0:
        source = source / force_scale
    expanded = y_matrix @ source @ x_matrix.T
    return expanded.ravel().tolist(), int(expanded.shape[1]), int(expanded.shape[0])
