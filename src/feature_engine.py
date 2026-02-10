"""
Feature detection, matching, and geometric alignment engine.

Implements ORB/SIFT feature detection, brute-force matching with
Lowe's ratio test, and RANSAC-based homography estimation for
aligning overlapping microscopy tile images.

Theory
------
- **ORB** (Oriented FAST and Rotated BRIEF) is a free, fast binary
  feature detector ideal for real-time stitching. It uses FAST corner
  detection + rotated BRIEF descriptors.

- **SIFT** (Scale-Invariant Feature Transform) offers superior accuracy
  for challenging illumination variations but is slower. Best for
  high-precision medical imaging.

- **Lowe's ratio test** filters ambiguous matches by comparing the
  distance of the best match to the second-best. Ratio < 0.75 indicates
  a distinctive, reliable match.

- **RANSAC homography** robustly estimates the 3×3 perspective
  transformation matrix from matched keypoints, rejecting outlier
  matches that don't fit the geometric model.

References
----------
- Rublee et al., "ORB: An efficient alternative to SIFT or SURF", ICCV 2011
- Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004
- Fischler & Bolles, "Random Sample Consensus", CACM 1981
"""

import cv2
import numpy as np
from dataclasses import dataclass

from .logger import get_logger

log = get_logger("features")


@dataclass
class MatchResult:
    """Result of pairwise feature matching and alignment."""

    homography: np.ndarray | None   # 3×3 transformation matrix
    num_matches: int                # total matches found
    num_inliers: int                # RANSAC inliers
    confidence: float               # inlier_ratio * match_quality
    avg_reproj_error: float         # average reprojection error (px)
    success: bool                   # whether alignment is usable


def create_detector(
    method: str = "orb",
    max_features: int = 5000,
) -> cv2.Feature2D:
    """Create a feature detector.

    Parameters
    ----------
    method : str
        'orb' or 'sift'.
    max_features : int
        Maximum number of keypoints to detect.

    Returns
    -------
    cv2.Feature2D
        Configured feature detector instance.
    """
    if method == "sift":
        log.debug("Using SIFT detector (nfeatures=%d)", max_features)
        return cv2.SIFT_create(nfeatures=max_features)
    else:
        log.debug("Using ORB detector (nfeatures=%d)", max_features)
        return cv2.ORB_create(nfeatures=max_features)


def detect_and_compute(
    image: np.ndarray,
    detector: cv2.Feature2D,
) -> tuple[list[cv2.KeyPoint], np.ndarray | None]:
    """Detect keypoints and compute descriptors for a single image.

    Converts to grayscale internally for detection.

    Parameters
    ----------
    image : np.ndarray
        BGR input image.
    detector : cv2.Feature2D
        Feature detector instance.

    Returns
    -------
    tuple
        (keypoints, descriptors) where descriptors may be None.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = detector.detectAndCompute(gray, None)
    log.debug("Detected %d keypoints", len(keypoints) if keypoints else 0)
    return keypoints, descriptors


def match_features(
    desc1: np.ndarray,
    desc2: np.ndarray,
    method: str = "orb",
    ratio: float = 0.75,
) -> list[cv2.DMatch]:
    """Match feature descriptors between two images using BFMatcher.

    Uses Hamming distance for ORB (binary descriptors) or L2 norm for
    SIFT (float descriptors), with Lowe's ratio test for filtering.

    Parameters
    ----------
    desc1, desc2 : np.ndarray
        Descriptors from two images.
    method : str
        'orb' (Hamming) or 'sift' (L2).
    ratio : float
        Lowe's ratio test threshold (0.0–1.0).

    Returns
    -------
    list of cv2.DMatch
        Filtered good matches.
    """
    if desc1 is None or desc2 is None:
        return []

    if len(desc1) < 2 or len(desc2) < 2:
        return []

    if method == "sift":
        norm_type = cv2.NORM_L2
    else:
        norm_type = cv2.NORM_HAMMING

    bf = cv2.BFMatcher(norm_type)

    try:
        raw_matches = bf.knnMatch(desc1, desc2, k=2)
    except cv2.error as e:
        log.warning("BFMatcher error: %s", e)
        return []

    # Lowe's ratio test
    good_matches = []
    for match_pair in raw_matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < ratio * n.distance:
                good_matches.append(m)

    log.debug(
        "Matching: %d raw → %d good (ratio=%.2f)",
        len(raw_matches), len(good_matches), ratio,
    )
    return good_matches


def compute_homography(
    kp1: list[cv2.KeyPoint],
    kp2: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
) -> MatchResult:
    """Compute homography matrix from matched keypoints via RANSAC.

    Parameters
    ----------
    kp1, kp2 : list of cv2.KeyPoint
        Keypoints from the two images.
    matches : list of cv2.DMatch
        Good matches between the images.
    min_matches : int
        Minimum matches required for a valid homography.
    ransac_thresh : float
        RANSAC reprojection threshold in pixels.

    Returns
    -------
    MatchResult
        Alignment result with homography, confidence, and error metrics.
    """
    if len(matches) < min_matches:
        log.debug(
            "Insufficient matches (%d < %d) — skipping homography",
            len(matches), min_matches,
        )
        return MatchResult(
            homography=None,
            num_matches=len(matches),
            num_inliers=0,
            confidence=0.0,
            avg_reproj_error=float("inf"),
            success=False,
        )

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_thresh)

    if H is None or mask is None:
        return MatchResult(
            homography=None,
            num_matches=len(matches),
            num_inliers=0,
            confidence=0.0,
            avg_reproj_error=float("inf"),
            success=False,
        )

    inliers = mask.ravel().sum()
    inlier_ratio = inliers / len(matches) if len(matches) > 0 else 0

    # Compute average reprojection error for inliers
    inlier_mask = mask.ravel().astype(bool)
    if inlier_mask.any():
        src_inlier = src_pts[inlier_mask]
        dst_inlier = dst_pts[inlier_mask]
        projected = cv2.perspectiveTransform(src_inlier, H)
        errors = np.sqrt(((projected - dst_inlier) ** 2).sum(axis=-1))
        avg_error = float(errors.mean())
    else:
        avg_error = float("inf")

    confidence = inlier_ratio * (len(matches) / max(min_matches, 1))
    confidence = min(confidence, 1.0)

    success = inliers >= min_matches and avg_error < ransac_thresh * 2

    log.debug(
        "Homography: %d inliers / %d matches (%.1f%%), error=%.2fpx, conf=%.3f",
        inliers, len(matches), inlier_ratio * 100, avg_error, confidence,
    )

    return MatchResult(
        homography=H,
        num_matches=len(matches),
        num_inliers=int(inliers),
        confidence=confidence,
        avg_reproj_error=avg_error,
        success=success,
    )


def compute_translation(
    kp1: list[cv2.KeyPoint],
    kp2: list[cv2.KeyPoint],
    matches: list[cv2.DMatch],
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
) -> MatchResult:
    """Compute translation-only alignment using estimateAffinePartial2D.

    Constrains the transform to translation + rotation + uniform scale,
    avoiding perspective distortion. Ideal for split/cropped images.

    Parameters
    ----------
    kp1, kp2 : list of cv2.KeyPoint
        Keypoints from the two images.
    matches : list of cv2.DMatch
        Good matches.
    min_matches : int
        Minimum matches required.
    ransac_thresh : float
        RANSAC threshold in pixels.

    Returns
    -------
    MatchResult
        Alignment result with a 3×3 homography-compatible matrix.
    """
    if len(matches) < min_matches:
        log.debug(
            "Insufficient matches (%d < %d) — skipping translation",
            len(matches), min_matches,
        )
        return MatchResult(
            homography=None, num_matches=len(matches),
            num_inliers=0, confidence=0.0,
            avg_reproj_error=float("inf"), success=False,
        )

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    # estimateAffinePartial2D: rotation + translation + uniform scale (4 DOF)
    affine, inlier_mask = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh,
    )

    if affine is None or inlier_mask is None:
        return MatchResult(
            homography=None, num_matches=len(matches),
            num_inliers=0, confidence=0.0,
            avg_reproj_error=float("inf"), success=False,
        )

    # Convert 2×3 affine to 3×3 homography format
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = affine

    inliers = int(inlier_mask.ravel().sum())
    inlier_ratio = inliers / len(matches) if len(matches) > 0 else 0

    # Compute reprojection error for inliers
    inlier_bool = inlier_mask.ravel().astype(bool)
    if inlier_bool.any():
        src_in = src_pts[inlier_bool]
        dst_in = dst_pts[inlier_bool]
        projected = cv2.transform(src_in, affine)
        errors = np.sqrt(((projected - dst_in) ** 2).sum(axis=-1))
        avg_error = float(errors.mean())
    else:
        avg_error = float("inf")

    confidence = min(inlier_ratio * (len(matches) / max(min_matches, 1)), 1.0)
    success = inliers >= min_matches and avg_error < ransac_thresh * 2

    log.debug(
        "Translation: %d inliers / %d matches (%.1f%%), error=%.2fpx, tx=%.1f ty=%.1f",
        inliers, len(matches), inlier_ratio * 100, avg_error, H[0, 2], H[1, 2],
    )

    return MatchResult(
        homography=H, num_matches=len(matches),
        num_inliers=inliers, confidence=confidence,
        avg_reproj_error=avg_error, success=success,
    )


def align_pair_phase(
    img1: np.ndarray,
    img2: np.ndarray,
) -> MatchResult:
    """Align two images using phase correlation (sub-pixel translation).

    Uses FFT-based cross-correlation to find the (dx, dy) shift.
    Best for overlapping crops of the same image (no rotation/scale).

    Parameters
    ----------
    img1, img2 : np.ndarray
        Two overlapping images.

    Returns
    -------
    MatchResult
        Alignment result with translation-only homography.
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64)

    # Ensure same size for phase correlation
    h = min(gray1.shape[0], gray2.shape[0])
    w = min(gray1.shape[1], gray2.shape[1])
    gray1 = gray1[:h, :w]
    gray2 = gray2[:h, :w]

    # Apply Hanning window to reduce edge effects
    hann = cv2.createHanningWindow((w, h), cv2.CV_64F)
    shift, response = cv2.phaseCorrelate(gray1 * hann, gray2 * hann)

    dx, dy = shift
    H = np.array([
        [1, 0, dx],
        [0, 1, dy],
        [0, 0, 1],
    ], dtype=np.float64)

    log.debug("Phase correlation: dx=%.2f, dy=%.2f, response=%.4f", dx, dy, response)

    return MatchResult(
        homography=H,
        num_matches=0,
        num_inliers=0,
        confidence=response,
        avg_reproj_error=0.0,
        success=response > 0.1,
    )


def align_pair(
    img1: np.ndarray,
    img2: np.ndarray,
    detector: cv2.Feature2D,
    method: str = "orb",
    ratio: float = 0.75,
    min_matches: int = 10,
    ransac_thresh: float = 5.0,
    align_mode: str = "homography",
) -> MatchResult:
    """Full pairwise alignment pipeline: detect → match → align.

    Parameters
    ----------
    img1, img2 : np.ndarray
        The two images to align (img2 is transformed onto img1 frame).
    detector : cv2.Feature2D
        Feature detector.
    method : str
        'orb' or 'sift'.
    ratio : float
        Lowe's ratio threshold.
    min_matches : int
        Minimum feature matches.
    ransac_thresh : float
        RANSAC threshold.
    align_mode : str
        'homography' (full perspective), 'translation' (rigid),
        or 'phase' (FFT correlation).

    Returns
    -------
    MatchResult
        Alignment result.
    """
    if align_mode == "phase":
        return align_pair_phase(img1, img2)

    kp1, desc1 = detect_and_compute(img1, detector)
    kp2, desc2 = detect_and_compute(img2, detector)

    matches = match_features(desc1, desc2, method=method, ratio=ratio)

    if align_mode == "translation":
        return compute_translation(
            kp1, kp2, matches,
            min_matches=min_matches,
            ransac_thresh=ransac_thresh,
        )

    return compute_homography(
        kp1, kp2, matches,
        min_matches=min_matches,
        ransac_thresh=ransac_thresh,
    )
