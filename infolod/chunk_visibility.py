import numpy as np
from numba import njit, prange


def extract_chunk_visibility_data(chunks_meta):
    """
    Precompute compact AABB data for chunk-level visibility tests.

    Returns:
        chunk_ids: list
        centers: np.float32[N, 3]
        extents: np.float32[N, 3]
        radii: np.float32[N]
    """
    chunk_ids = []
    centers = []
    extents = []
    radii = []

    for chunk_id, meta in chunks_meta.items():
        aabb = meta.get("aabb")
        if aabb is None:
            continue

        aabb_min = np.asarray(aabb[0], dtype=np.float32)
        aabb_max = np.asarray(aabb[1], dtype=np.float32)

        center = 0.5 * (aabb_min + aabb_max)
        extent = 0.5 * (aabb_max - aabb_min)

        chunk_ids.append(chunk_id)
        centers.append(center)
        extents.append(extent)
        radii.append(np.sqrt(np.sum(extent * extent)))

    if not centers:
        return (
            [],
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        chunk_ids,
        np.ascontiguousarray(np.asarray(centers, dtype=np.float32)),
        np.ascontiguousarray(np.asarray(extents, dtype=np.float32)),
        np.ascontiguousarray(np.asarray(radii, dtype=np.float32)),
    )


@njit(cache=True, fastmath=True)
def _project_chunk_score(
    cx, cy, cz,
    ex, ey, ez,
    fx, fy,
    cx0, cy0,
    img_w,
    img_h,
    min_u,
    max_u,
    min_v,
    max_v,
):
    """
    Conservative projected screen coverage estimate from camera-space AABB.
    """
    z_near = cz - ez
    if z_near <= 1e-3:
        z_near = 1e-3

    u_center = fx * (cx / z_near) + cx0
    v_center = fy * (cy / z_near) + cy0
    u_radius = fx * (ex / z_near)
    v_radius = fy * (ey / z_near)

    u0 = u_center - u_radius
    u1 = u_center + u_radius
    v0 = v_center - v_radius
    v1 = v_center + v_radius

    if u1 < min_u or u0 > max_u or v1 < min_v or v0 > max_v:
        return 0.0

    clipped_u0 = min(max(u0, min_u), max_u)
    clipped_u1 = min(max(u1, min_u), max_u)
    clipped_v0 = min(max(v0, min_v), max_v)
    clipped_v1 = min(max(v1, min_v), max_v)

    width = clipped_u1 - clipped_u0
    height = clipped_v1 - clipped_v0
    if width <= 0.0 or height <= 0.0:
        return 0.0

    area = width * height
    return area / max(img_w * img_h, 1.0)


@njit(parallel=True, cache=True, fastmath=True)
def cull_chunks_camera_aabb(
    centers,
    extents,
    extrinsic,
    intrinsic,
    image_width,
    image_height,
    margin,
    min_projected_area_ratio=0.0,
):
    """
    Chunk-level visibility culling using camera-space AABB.

    The test is conservative and does not rely on a hard max_distance cutoff.
    It keeps chunks that are in front of the camera and whose conservative
    projected screen-space rectangle intersects the viewport.
    """
    num_chunks = centers.shape[0]
    mask = np.zeros(num_chunks, dtype=np.bool_)
    scores = np.zeros(num_chunks, dtype=np.float32)

    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    cx0 = intrinsic[0, 2]
    cy0 = intrinsic[1, 2]

    r00, r01, r02 = extrinsic[0, 0], extrinsic[0, 1], extrinsic[0, 2]
    r10, r11, r12 = extrinsic[1, 0], extrinsic[1, 1], extrinsic[1, 2]
    r20, r21, r22 = extrinsic[2, 0], extrinsic[2, 1], extrinsic[2, 2]
    t0, t1, t2 = extrinsic[0, 3], extrinsic[1, 3], extrinsic[2, 3]

    ar00, ar01, ar02 = abs(r00), abs(r01), abs(r02)
    ar10, ar11, ar12 = abs(r10), abs(r11), abs(r12)
    ar20, ar21, ar22 = abs(r20), abs(r21), abs(r22)

    min_u = -image_width * margin
    max_u = image_width * (1.0 + margin)
    min_v = -image_height * margin
    max_v = image_height * (1.0 + margin)

    for i in prange(num_chunks):
        wx = centers[i, 0]
        wy = centers[i, 1]
        wz = centers[i, 2]
        ex = extents[i, 0]
        ey = extents[i, 1]
        ez = extents[i, 2]

        cam_x = r00 * wx + r01 * wy + r02 * wz + t0
        cam_y = r10 * wx + r11 * wy + r12 * wz + t1
        cam_z = r20 * wx + r21 * wy + r22 * wz + t2

        extent_cam_x = ar00 * ex + ar01 * ey + ar02 * ez
        extent_cam_y = ar10 * ex + ar11 * ey + ar12 * ez
        extent_cam_z = ar20 * ex + ar21 * ey + ar22 * ez

        z_max = cam_z + extent_cam_z
        if z_max <= 1e-3:
            continue

        z_near = cam_z - extent_cam_z
        if z_near <= 1e-3:
            z_near = 1e-3

        u_center = fx * (cam_x / z_near) + cx0
        v_center = fy * (cam_y / z_near) + cy0
        u_radius = fx * (extent_cam_x / z_near)
        v_radius = fy * (extent_cam_y / z_near)

        u_min = u_center - u_radius
        u_max = u_center + u_radius
        v_min = v_center - v_radius
        v_max = v_center + v_radius

        if u_max < min_u or u_min > max_u or v_max < min_v or v_min > max_v:
            continue

        score = _project_chunk_score(
            cam_x,
            cam_y,
            cam_z,
            extent_cam_x,
            extent_cam_y,
            extent_cam_z,
            fx,
            fy,
            cx0,
            cy0,
            image_width,
            image_height,
            min_u,
            max_u,
            min_v,
            max_v,
        )

        if score < min_projected_area_ratio:
            continue

        mask[i] = True
        scores[i] = score

    return mask, scores


def summarize_visibility(mask, scores):
    """
    Small helper for debug logging.
    """
    visible_count = int(mask.sum())
    if visible_count == 0:
        return {
            "visible_chunks": 0,
            "avg_score": 0.0,
            "max_score": 0.0,
        }

    visible_scores = scores[mask]
    return {
        "visible_chunks": visible_count,
        "avg_score": float(np.mean(visible_scores)),
        "max_score": float(np.max(visible_scores)),
    }
