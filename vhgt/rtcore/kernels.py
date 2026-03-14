"""VHGT RT Core Warp Kernels.

GPU kernels for RT-accelerated wave field mesh construction and sampling.
These kernels use wp.mesh_query_ray() which leverages NVIDIA RT cores
for hardware-accelerated BVH traversal and ray-triangle intersection.
"""

import warp as wp

wp.init()


@wp.kernel
def build_wave_heightfield_kernel(
    freqs: wp.array(dtype=wp.float32),
    amps: wp.array(dtype=wp.float32),
    phases: wp.array(dtype=wp.float32),
    coeff_x: wp.array(dtype=wp.float32),
    coeff_y: wp.array(dtype=wp.float32),
    n_waves: int,
    grid_res: int,
    vertices: wp.array(dtype=wp.vec3),
):
    """Build wave heightfield vertices for mesh creation.

    Generates a 3D heightfield mesh where:
    - x, y = grid coordinates normalized to [0, 1]
    - z = wave interference value (sum of sinusoidal waves)
    """
    i, j = wp.tid()
    if i >= grid_res or j >= grid_res:
        return

    x = wp.float32(i) / wp.float32(grid_res - 1)
    y = wp.float32(j) / wp.float32(grid_res - 1)

    z = wp.float32(0.0)
    for w in range(n_waves):
        freq = freqs[w]
        amp = amps[w]
        phase = phases[w]
        cx = coeff_x[w]
        cy = coeff_y[w]

        wave_phase = 6.28318530718 * freq * (cx * x + cy * y) + phase
        z = z + amp * wp.sin(wave_phase)

    z = z / wp.sqrt(wp.float32(n_waves))

    idx = i * grid_res + j
    vertices[idx] = wp.vec3(x, y, z)


@wp.kernel
def build_mesh_indices_kernel(
    grid_res: int,
    indices: wp.array(dtype=wp.int32),
):
    """Build triangle indices for heightfield mesh.

    Each grid cell becomes 2 triangles (6 indices).
    """
    i, j = wp.tid()
    if i >= grid_res - 1 or j >= grid_res - 1:
        return

    v00 = i * grid_res + j
    v10 = (i + 1) * grid_res + j
    v01 = i * grid_res + (j + 1)
    v11 = (i + 1) * grid_res + (j + 1)

    cell_idx = i * (grid_res - 1) + j
    tri_base = cell_idx * 6

    indices[tri_base + 0] = v00
    indices[tri_base + 1] = v10
    indices[tri_base + 2] = v01
    indices[tri_base + 3] = v10
    indices[tri_base + 4] = v11
    indices[tri_base + 5] = v01


@wp.kernel
def rt_sample_weight_tile_kernel(
    mesh_id: wp.uint64,
    tile_row_start: int,
    tile_rows: int,
    out_features: int,
    in_features: int,
    scale: float,
    tile_output: wp.array2d(dtype=wp.float32),
):
    """Generate a tile of the weight matrix via RT core ray casting.

    Instead of materializing the full [out, in] weight matrix, generates
    only a [tile_rows, in_features] tile. The caller streams tiles through
    a small buffer, multiplies each against the input, and accumulates.

    Total weight buffer = tile_rows * in_features * 4 bytes (typically ~400 KB)
    instead of out_features * in_features * 4 bytes (typically ~28 MB).

    Args:
        mesh_id: Warp mesh ID for the wave heightfield.
        tile_row_start: First output row in this tile.
        tile_rows: Number of rows in this tile.
        out_features: Total output features (for coordinate normalization).
        in_features: Number of input features (columns).
        scale: Output scaling factor.
        tile_output: Output tile [tile_rows, in_features].
    """
    local_row, j = wp.tid()
    if local_row >= tile_rows or j >= in_features:
        return

    i = tile_row_start + local_row

    x = wp.float32(i) / wp.float32(out_features)
    y = wp.float32(j) / wp.float32(in_features)

    ray_origin = wp.vec3(x, y, 10.0)
    ray_dir = wp.vec3(0.0, 0.0, -1.0)

    # RT CORE OPERATION: hardware-accelerated ray-mesh intersection
    query = wp.mesh_query_ray(mesh_id, ray_origin, ray_dir, 100.0)

    if query.result:
        tile_output[local_row, j] = scale * (10.0 - query.t)
    else:
        tile_output[local_row, j] = 0.0


@wp.kernel
def rt_sample_weight_tile_bilinear_kernel(
    mesh_id: wp.uint64,
    tile_row_start: int,
    tile_rows: int,
    out_features: int,
    in_features: int,
    scale: float,
    tile_output: wp.array2d(dtype=wp.float32),
):
    """Generate a weight tile with bilinear interpolation (4 rays per weight).

    Smoother gradient flow during training at the cost of 4x rays per weight.

    Args:
        mesh_id: Warp mesh ID for the wave heightfield.
        tile_row_start: First output row in this tile.
        tile_rows: Number of rows in this tile.
        out_features: Total output features (for coordinate normalization).
        in_features: Number of input features (columns).
        scale: Output scaling factor.
        tile_output: Output tile [tile_rows, in_features].
    """
    local_row, j = wp.tid()
    if local_row >= tile_rows or j >= in_features:
        return

    i = tile_row_start + local_row

    x = wp.float32(i) / wp.float32(out_features)
    y = wp.float32(j) / wp.float32(in_features)

    dx = 0.5 / wp.float32(out_features)
    dy = 0.5 / wp.float32(in_features)

    z_sum = wp.float32(0.0)
    count = wp.float32(0.0)

    for di in range(-1, 2, 2):
        for dj in range(-1, 2, 2):
            sx = wp.clamp(x + wp.float32(di) * dx * 0.5, 0.0, 1.0)
            sy = wp.clamp(y + wp.float32(dj) * dy * 0.5, 0.0, 1.0)

            ray_origin = wp.vec3(sx, sy, 10.0)
            ray_dir = wp.vec3(0.0, 0.0, -1.0)

            query = wp.mesh_query_ray(mesh_id, ray_origin, ray_dir, 100.0)
            if query.result:
                hit_z = 10.0 - query.t
                z_sum = z_sum + hit_z
                count = count + 1.0

    if count > 0.0:
        tile_output[local_row, j] = scale * z_sum / count
    else:
        tile_output[local_row, j] = 0.0
