import torch


def filter_points_by_frustum(
    combined_rendering_data,
    extrinsic,
    intrinsic,
    image_width,
    image_height,
    margin=0.05,
    near_eps=1e-3,
):
    """
    Conservative point-level frustum filtering using Gaussian centers.

    This is intentionally lightweight:
    - keep points in front of camera
    - keep points whose projected centers fall within the viewport + margin
    - do not attempt occlusion filtering here
    """
    positions = combined_rendering_data.get("positions")
    if positions is None or positions.numel() == 0:
        return combined_rendering_data, None

    device = positions.device
    dtype = positions.dtype

    if extrinsic.device != device:
        extrinsic = extrinsic.to(device=device, dtype=dtype)
    else:
        extrinsic = extrinsic.to(dtype=dtype)

    if intrinsic.device != device:
        intrinsic = intrinsic.to(device=device, dtype=dtype)
    else:
        intrinsic = intrinsic.to(dtype=dtype)

    ones = torch.ones((positions.shape[0], 1), device=device, dtype=dtype)
    positions_h = torch.cat([positions, ones], dim=1)
    camera_points = positions_h @ extrinsic.t()

    z = camera_points[:, 2]
    front_mask = z > near_eps
    if not torch.any(front_mask):
        return combined_rendering_data, front_mask

    camera_xyz = camera_points[:, :3]
    projected = camera_xyz @ intrinsic.t()
    proj_z = projected[:, 2]
    valid_proj = proj_z.abs() > near_eps

    u = projected[:, 0] / torch.clamp(proj_z, min=near_eps)
    v = projected[:, 1] / torch.clamp(proj_z, min=near_eps)

    margin_x = float(image_width) * float(margin)
    margin_y = float(image_height) * float(margin)

    screen_mask = (
        (u >= -margin_x) &
        (u <= float(image_width) + margin_x) &
        (v >= -margin_y) &
        (v <= float(image_height) + margin_y)
    )

    mask = front_mask & valid_proj & screen_mask

    filtered = {}
    for key, value in combined_rendering_data.items():
        if value is None:
            filtered[key] = None
        elif torch.is_tensor(value) and value.shape[0] == mask.shape[0]:
            filtered[key] = value[mask]
        else:
            filtered[key] = value

    return filtered, mask
