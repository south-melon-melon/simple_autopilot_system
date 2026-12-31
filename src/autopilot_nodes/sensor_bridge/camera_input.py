"""Validation for decoded images entering the perception pipeline."""

import numpy as np

from ..common.config import stamp_ns


def validate_calibration(cal):
    width, height = cal.get('width'), cal.get('height')
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError('相机标定的 width 和 height 必须是正整数')
    for key, shape in (('K', (3, 3)), ('T_vehicle_to_camera', (4, 4))):
        matrix = np.asarray(cal[key], dtype=float)
        if matrix.shape != shape or not np.isfinite(matrix).all():
            raise ValueError(f'相机标定矩阵 {key} 的尺寸或数值无效')
    k = np.asarray(cal['K'], dtype=float)
    distortion = np.asarray(cal['D'], dtype=float)
    if min(k[0, 0], k[1, 1]) <= 0 or not np.allclose(k[2], [0, 0, 1]):
        raise ValueError('相机标定内参 K 无效')
    if distortion.ndim != 1 or distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
        raise ValueError('相机标定畸变系数 D 无效')
    transform = np.asarray(cal['T_vehicle_to_camera'], dtype=float)
    if not np.allclose(transform[3], [0, 0, 0, 1]) or not np.isfinite(float(cal.get('z_ground', 0))):
        raise ValueError('相机标定外参或地面高度无效')


def image_error(msg, cal, frame_id, now_ns, max_age_ns):
    if msg.header.frame_id != frame_id:
        return f'相机坐标系 {msg.header.frame_id!r} 与配置 {frame_id!r} 不符'
    if (msg.width, msg.height) != (cal['width'], cal['height']):
        return (f'图像尺寸 {msg.width}×{msg.height} 与标定 '
                f'{cal["width"]}×{cal["height"]} 不符')
    if msg.encoding != 'bgr8' or msg.step != msg.width * 3 or len(msg.data) != msg.height * msg.step:
        return '图像必须为紧密排列的 bgr8，且数据长度与尺寸一致'
    stamp = stamp_ns(msg)
    if stamp <= 0 or not -50_000_000 <= now_ns - stamp <= max_age_ns:
        return '图像采样时间戳缺失、过期或超前'
    return ''
