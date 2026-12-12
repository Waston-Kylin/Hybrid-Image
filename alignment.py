"""
Image size unification & feature alignment module:
- Size alignment (center-crop with proportional scaling / direct stretching to target size)
- Manual feature point alignment (2 points similarity transform, 3 points affine transform, >=4 points affine or homography)
- Automatic feature matching alignment (SIFT / ORB + KNN ratio test + RANSAC affine/homography)
"""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np


Point2D = Tuple[float, float]


@dataclass
class AlignmentResult:
    aligned_image: np.ndarray
    success: bool
    message: str
    matched_count: int = 0
    inlier_count: int = 0
    matrix: np.ndarray | None = None


def match_canvas_size(
    src_img: np.ndarray,
    target_shape: Tuple[int, int],
    keep_aspect_crop: bool = True,
) -> np.ndarray:
    """
    unify `src_img` to target_shape = (height, width)。
    keep_aspect_crop=True: scale proportionally & center-crop to target size
    False: resize to the target width / height
    """
    th, tw = target_shape[:2]
    sh, sw = src_img.shape[:2]
    if (sh, sw) == (th, tw):
        return src_img.copy()

    if not keep_aspect_crop:
        return cv2.resize(src_img, (tw, th), interpolation=cv2.INTER_AREA if sh > th else cv2.INTER_LINEAR)

    scale = max(tw / float(sw), th / float(sh))
    new_w = max(tw, int(round(sw * scale)))
    new_h = max(th, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(src_img, (new_w, new_h), interpolation=interp)

    y0 = (new_h - th) // 2
    x0 = (new_w - tw) // 2
    return resized[y0 : y0 + th, x0 : x0 + tw].copy()


def _estimate_two_point_similarity(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """
    calculate similarity transform matrix (2x3) from two pairs of feature points: translation + rotation + uniform scaling
    """
    p1, p2 = src_pts[0], src_pts[1]
    q1, q2 = dst_pts[0], dst_pts[1]

    v_src = p2 - p1
    v_dst = q2 - q1
    len_src = float(np.linalg.norm(v_src))
    len_dst = float(np.linalg.norm(v_dst))
    if len_src < 1e-5 or len_dst < 1e-5:
        raise ValueError("选取的两个特征点距离过近，无法计算旋转与缩放。")

    scale = len_dst / len_src
    angle_src = np.arctan2(v_src[1], v_src[0])
    angle_dst = np.arctan2(v_dst[1], v_dst[0])
    theta = angle_dst - angle_src

    cos_t = scale * np.cos(theta)
    sin_t = scale * np.sin(theta)

    tx = q1[0] - (cos_t * p1[0] - sin_t * p1[1])
    ty = q1[1] - (sin_t * p1[0] + cos_t * p1[1])

    return np.array([[cos_t, -sin_t, tx], [sin_t, cos_t, ty]], dtype=np.float32)


def align_manual_points(
    src_img: np.ndarray,
    dst_shape: Tuple[int, int],
    src_points: List[Point2D],
    dst_points: List[Point2D],
    transform_mode: str = "auto",
) -> AlignmentResult:
    """
    manually calibrate correspoding feature points, turn `src_img` to coordinate system of `dst`:
    - 2 points: similarity transform (translation + rotation + uniform scaling)
    - 3 points: affine transform (translation + rotation + scaling + shear)
    - >=4 points: affine transform or homography (perspective transform)
    """
    n = min(len(src_points), len(dst_points))
    if n < 2:
        return AlignmentResult(
            aligned_image=match_canvas_size(src_img, dst_shape),
            success=False,
            message="手动对齐至少需在两张图上各标定 2 个对应特征点。",
        )

    th, tw = dst_shape[:2]
    pts_src = np.array(src_points[:n], dtype=np.float32)
    pts_dst = np.array(dst_points[:n], dtype=np.float32)

    try:
        if n == 2 or transform_mode == "similarity":
            if n == 2:
                M = _estimate_two_point_similarity(pts_src, pts_dst)
            else:
                M, _ = cv2.estimateAffinePartial2D(pts_src, pts_dst)
                if M is None:
                    raise ValueError("无法从所选特征点估计相似变换。")
            warped = cv2.warpAffine(
                src_img,
                M,
                (tw, th),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            return AlignmentResult(
                aligned_image=warped,
                success=True,
                message=f"手动对齐完成（相似变换，使用 {n} 对特征点）。",
                matched_count=n,
                inlier_count=n,
                matrix=M,
            )

        if n == 3 or (n >= 4 and transform_mode in ("auto", "affine")):
            if n == 3:
                M = cv2.getAffineTransform(pts_src[:3], pts_dst[:3])
            else:
                M, inliers = cv2.estimateAffine2D(pts_src, pts_dst)
                if M is None:
                    raise ValueError("无法从所选特征点估计仿射变换。")
            warped = cv2.warpAffine(
                src_img,
                M,
                (tw, th),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            return AlignmentResult(
                aligned_image=warped,
                success=True,
                message=f"手动对齐完成（仿射变换，使用 {n} 对特征点）。",
                matched_count=n,
                inlier_count=n,
                matrix=M,
            )

        # n >= 4 & homography
        H, mask = cv2.findHomography(pts_src, pts_dst, method=0)
        if H is None:
            raise ValueError("无法从所选特征点求解单应性矩阵。")
        warped = cv2.warpPerspective(
            src_img,
            H,
            (tw, th),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return AlignmentResult(
            aligned_image=warped,
            success=True,
            message=f"手动对齐完成（单应性变换，使用 {n} 对特征点）。",
            matched_count=n,
            inlier_count=n,
            matrix=H,
        )
    except Exception as exc:
        return AlignmentResult(
            aligned_image=match_canvas_size(src_img, dst_shape),
            success=False,
            message=f"手动对齐失败：{exc}",
        )


def align_auto_features(
    src_img: np.ndarray,
    dst_img: np.ndarray,
    detector_type: str = "SIFT",
    transform_type: str = "affine",
    ratio_thresh: float = 0.75,
) -> AlignmentResult:
    """
    Automatic feature matching & alignment:
    Supports SIFT or ORB to extract keypoints and descriptors,
    filters good matches via KNN ratio test,
    estimates affine (more robust, less prone to perspective tearing) or homography transform using RANSAC.
    """
    th, tw = dst_img.shape[:2]
    src_resized = match_canvas_size(src_img, (th, tw))

    src_gray = cv2.cvtColor(src_resized, cv2.COLOR_RGB2GRAY) if src_resized.ndim == 3 else src_resized
    dst_gray = cv2.cvtColor(dst_img, cv2.COLOR_RGB2GRAY) if dst_img.ndim == 3 else dst_img

    if src_gray.dtype != np.uint8:
        src_gray = np.clip(src_gray * 255.0, 0, 255).astype(np.uint8)
    if dst_gray.dtype != np.uint8:
        dst_gray = np.clip(dst_gray * 255.0, 0, 255).astype(np.uint8)

    det_name = detector_type.upper()
    if det_name == "SIFT" and hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=2000)
        norm_type = cv2.NORM_L2
    else:
        det_name = "ORB"
        detector = cv2.ORB_create(nfeatures=2500)
        norm_type = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(src_gray, None)
    kp2, des2 = detector.detectAndCompute(dst_gray, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return AlignmentResult(
            aligned_image=src_resized,
            success=False,
            message=f"{det_name} 检测到的特征点过少，建议使用“手动选点对齐”标定主体关键位置。",
        )

    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    knn_matches = matcher.knnMatch(des1, des2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < ratio_thresh * n.distance:
                good_matches.append(m)

    min_matches = 4 if transform_type == "homography" else 3
    if len(good_matches) < max(6, min_matches):
        return AlignmentResult(
            aligned_image=src_resized,
            success=False,
            matched_count=len(good_matches),
            message=(
                f"{det_name} 仅找到 {len(good_matches)} 对匹配点，建议使用“手动选点对齐”点击轮廓点。"
            ),
        )

    pts_src = np.float32([kp1[m.queryIdx].pt for m in good_matches])
    pts_dst = np.float32([kp2[m.trainIdx].pt for m in good_matches])

    if transform_type == "homography":
        H, mask = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)
        inliers = int(mask.sum()) if mask is not None else 0
        if H is None or inliers < 4:
            return AlignmentResult(
                aligned_image=src_resized,
                success=False,
                matched_count=len(good_matches),
                inlier_count=inliers,
                message=f"{det_name} RANSAC 单应性估计内点不足（{inliers}/{len(good_matches)}），建议改用手动选点对齐。",
            )
        # 检查单应性矩阵行列式是否合理，避免极端透视折叠
        det_val = float(np.linalg.det(H[:2, :2]))
        if det_val < 0.15 or det_val > 6.5:
            return AlignmentResult(
                aligned_image=src_resized,
                success=False,
                matched_count=len(good_matches),
                inlier_count=inliers,
                message=f"{det_name} 自动匹配透视变换畸变过大，已保留基础尺寸对齐；建议使用手动选点对齐。",
            )
        warped = cv2.warpPerspective(
            src_resized,
            H,
            (tw, th),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        return AlignmentResult(
            aligned_image=warped,
            success=True,
            matched_count=len(good_matches),
            inlier_count=inliers,
            matrix=H,
            message=f"{det_name} 自动单应性对齐成功（匹配 {len(good_matches)} 对，内点 {inliers} 对）。",
        )

    # estimateAffinePartial2D / estimateAffine2D
    if transform_type == "similarity":
        M, mask = cv2.estimateAffinePartial2D(pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    else:
        M, mask = cv2.estimateAffine2D(pts_src, pts_dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)

    inliers = int(mask.sum()) if mask is not None else 0
    if M is None or inliers < 3:
        return AlignmentResult(
            aligned_image=src_resized,
            success=False,
            matched_count=len(good_matches),
            inlier_count=inliers,
            message=f"{det_name} RANSAC 仿射估计内点不足（{inliers}/{len(good_matches)}），建议改用手动选点对齐。",
        )

    det_val = float(np.linalg.det(M[:, :2]))
    if det_val < 0.2 or det_val > 5.0:
        return AlignmentResult(
            aligned_image=src_resized,
            success=False,
            matched_count=len(good_matches),
            inlier_count=inliers,
            message=f"{det_name} 自动匹配估计的缩放/剪切异常，已保留基础对齐；建议使用手动选点对齐。",
        )

    warped = cv2.warpAffine(
        src_resized,
        M,
        (tw, th),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return AlignmentResult(
        aligned_image=warped,
        success=True,
        matched_count=len(good_matches),
        inlier_count=inliers,
        matrix=M,
        message=f"{det_name} 自动仿射对齐成功（匹配 {len(good_matches)} 对，内点 {inliers} 对）。",
    )
