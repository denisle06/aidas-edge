"""Eye-crop geometry shared by data prep, evaluation and the AiDAS-Edge integration.

YuNet face row: x, y, w, h, right eye (4,5), left eye (6,7), nose (8,9),
right mouth corner (10,11), left mouth corner (12,13), score (14).
"""
import math

import cv2
import numpy as np

CROP = 64
SIDE_FRAC = 0.6
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def eye_affines(face_row, out=CROP, side_frac=SIDE_FRAC):
    """Return [(A, square_corners_in_frame), ...] for (right eye, left eye).

    A is the 2x3 affine mapping frame pixels -> out x out crop (eye line level,
    left eye mirrored). Corners are the crop square in frame coordinates.
    """
    f = np.asarray(face_row, np.float64)
    r = f[4:6]
    l = f[6:8]
    d = float(np.hypot(*(l - r)))
    if d < 1e-6:
        raise ValueError("degenerate eye distance")
    ang = math.atan2(l[1] - r[1], l[0] - r[0])
    c, s = math.cos(-ang), math.sin(-ang)
    mid = (r + l) / 2.0
    R = np.array([[c, -s], [s, c]])  # rotates the eye line to horizontal
    side = side_frac * d
    scale = out / side
    res = []
    for eye, mirror in ((r, False), (l, True)):
        e_rot = R @ (eye - mid)  # eye centre in rotated coords (about mid)
        # crop pixel u = scale * (R (p - mid) - e_rot) + out/2   (then mirror for left)
        A = np.zeros((2, 3))
        A[:, :2] = scale * R
        A[:, 2] = scale * (-(R @ mid) - e_rot) + out / 2.0
        if mirror:
            A[0, :] = -A[0, :]
            A[0, 2] += out
        half = side / 2.0
        sq = np.array([[-half, -half], [half, -half], [half, half], [-half, half]]) + e_rot
        corners = (R.T @ sq.T).T + mid
        res.append((A, corners))
    return res


def eye_crops(frame, face_row, out=CROP):
    """Two grayscale out x out crops (right eye, left eye mirrored) + frame bboxes [x1,y1,x2,y2]."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape[:2]
    crops, boxes = [], []
    for A, corners in eye_affines(face_row, out):
        crops.append(cv2.warpAffine(gray, A, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
        x1, y1 = corners.min(0)
        x2, y2 = corners.max(0)
        boxes.append([float(np.clip(x1, 0, W)), float(np.clip(y1, 0, H)), float(np.clip(x2, 0, W)), float(np.clip(y2, 0, H))])
    return crops, boxes


def square_resize(gray, out=CROP):
    h, w = gray.shape[:2]
    m = max(h, w)
    top = (m - h) // 2
    left = (m - w) // 2
    sq = cv2.copyMakeBorder(gray, top, m - h - top, left, m - w - left, cv2.BORDER_REPLICATE)
    return cv2.resize(sq, (out, out), interpolation=cv2.INTER_AREA if m > out else cv2.INTER_LINEAR)


def to_input(crops):
    """List of HxW uint8 gray crops -> float32 NCHW, gray copied to 3 ch, ImageNet normalised."""
    x = np.stack([c.astype(np.float32) / 255.0 for c in crops])[..., None].repeat(3, -1)
    x = (x - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2), dtype=np.float32)


def pitch_ratio(face_row):
    f = np.asarray(face_row, np.float64)
    eye_y = (f[5] + f[7]) / 2
    mouth_y = (f[11] + f[13]) / 2
    den = mouth_y - eye_y
    return float((f[9] - eye_y) / den) if abs(den) > 1e-6 else float("nan")


def largest_face(det_rows):
    if det_rows is None or len(det_rows) == 0:
        return None
    return max(det_rows, key=lambda r: r[2] * r[3])


def face_ok(row, min_score=0.8):
    if row is None or row[14] < min_score:
        return False
    x, y, w, h = row[:4]
    for ex, ey in ((row[4], row[5]), (row[6], row[7])):
        if not (x <= ex <= x + w and y <= ey <= y + h):
            return False
    return True
