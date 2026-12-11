import cv2
import numpy as np
from PIL import Image


def bounds(points):
    return (*points.min(axis=0).tolist(), *points.max(axis=0).tolist())


def size(box):
    return box[2] - box[0], box[3] - box[1]


def overlap(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0])),
            max(0, min(a[3], b[3]) - max(a[1], b[1])))


def points_from_evidence(polygon, frame):
    if len(polygon) != 4:
        raise ValueError('Expected a polygon in TL, TR, BR, BL order')
    points = np.asarray([(p['x'] * frame[0], p['y'] * frame[1]) for p in polygon], dtype=np.float32)
    if not np.isfinite(points).all() or not cv2.isContourConvex(points):
        raise ValueError('Non-finite or non-convex polygon')
    if cv2.contourArea(points, oriented=True) <= 0:
        raise ValueError('Expected clockwise polygon points in image coordinates')
    return points


def union_polygon(polygons):
    if len(polygons) == 1:
        return polygons[0]
    first, last = polygons[0], polygons[-1]
    axis = (last[[0, 3]].mean(0) - first[[0, 3]].mean(0))
    axis /= np.linalg.norm(axis)
    vertical = np.asarray([-axis[1], axis[0]], dtype=np.float32)
    matrix = np.stack([axis, vertical], axis=1)
    coords = np.concatenate(polygons) @ matrix
    x1, y1, x2, y2 = bounds(coords)
    return np.asarray([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32) @ matrix.T


def crop_polygon(image, polygon):
    """Rectify a line using an absolute-pixel TL, TR, BR, BL quadrilateral."""
    points = np.asarray(polygon, dtype=np.float32)
    width = round(max(np.linalg.norm(points[1] - points[0]), np.linalg.norm(points[2] - points[3])))
    height = round(max(np.linalg.norm(points[3] - points[0]), np.linalg.norm(points[2] - points[1])))
    if min(width, height) < 3:
        raise ValueError('Degenerate text crop')
    target = np.asarray([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(points, target)
    return Image.fromarray(cv2.warpPerspective(np.asarray(image), matrix, (width, height),
                                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))


def trim_index_prefix(image, points, prefix):
    """Find a visible vertical separator after the receipt index in a fused OCR block."""
    crop = crop_polygon(image, points).convert('L')
    pixels = np.asarray(crop)
    h, w = pixels.shape
    if h < 12 or w < h:
        return None
    _, dark = cv2.threshold(pixels, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    active = np.count_nonzero(dark, axis=0) >= max(2, round(0.06 * h))
    boundaries = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    count = len(prefix)
    if len(boundaries) <= count:
        return None
    lead, end = boundaries[0, 0], boundaries[count - 1, 1]
    next_start = boundaries[count, 0]
    if lead > 0.4 * h or not 0.16 * h <= end - lead <= 0.82 * h * count:
        return None
    if next_start - end < max(2, round(0.08 * h)):
        return None
    for char, (start, stop) in zip(prefix, boundaries):
        ys = np.where(dark[:, start:stop])[0]
        low_mark = char in '.,:'
        if char.isdigit() and np.ptp(ys) < 0.36 * h:
            return None
        if low_mark and (np.ptp(ys) > 0.47 * h or np.median(ys) < 0.45 * h):
            return None
        if char in '/)' and np.ptp(ys) < 0.30 * h:
            return None
    cut = (end + next_start) / 2
    source = np.asarray([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    inverse = cv2.getPerspectiveTransform(source, points)
    trimmed = np.asarray([[[cut, 0], [w - 1, 0], [w - 1, h - 1], [cut, h - 1]]], dtype=np.float32)
    return cv2.perspectiveTransform(trimmed, inverse)[0]
