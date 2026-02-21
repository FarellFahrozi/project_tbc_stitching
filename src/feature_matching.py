"""
Feature Matching module — Tier 2 Hybrid:
  Primary: LoFTR (deep learning, via kornia) — detector-free dense matching
  Fallback: SIFT + FLANN (classical OpenCV)
"""

import logging
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Try to import deep learning modules
_HAS_TORCH = False
_HAS_KORNIA = False

try:
    import torch
    _HAS_TORCH = True
    try:
        import kornia
        from kornia.feature import LoFTR
        _HAS_KORNIA = True
        logger.debug("LoFTR (kornia) available — using deep learning matcher")
    except ImportError:
        logger.debug("kornia not available — will use SIFT fallback")
except ImportError:
    logger.debug("torch not available — will use SIFT fallback")


class LoFTRMatcher:
    """
    Deep learning feature matcher using LoFTR (Local Feature Transformer).
    Detector-free: directly produces dense correspondences without keypoint detection.
    Excellent for low-texture and repetitive patterns (microscopy).
    """

    def __init__(self, pretrained: str = "outdoor", device: Optional[str] = None):
        """
        Args:
            pretrained: 'outdoor' or 'indoor' pretrained weights
            device: 'cuda', 'cpu', or None for auto-detect
        """
        if not _HAS_KORNIA:
            raise RuntimeError("kornia is required for LoFTR. Install: pip install kornia")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Initializing LoFTR ({pretrained}) on {self.device}")
        self.matcher = LoFTR(pretrained=pretrained).to(self.device).eval()

    def match(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        confidence_threshold: float = 0.5,
        max_keypoints: int = 2000,
        resize_max: int = 840,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Match features between two images using LoFTR.

        Args:
            img1, img2: BGR images (np.ndarray)
            confidence_threshold: Minimum confidence to keep a match
            max_keypoints: Maximum number of keypoints to return
            resize_max: Resize images so max dim <= this (LoFTR memory)

        Returns:
            (pts1, pts2, confidences) — matched point coordinates and confidence scores
        """
        # Convert to grayscale float32 tensors
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # Resize for LoFTR memory constraints
        h1, w1 = gray1.shape
        h2, w2 = gray2.shape
        scale1 = min(resize_max / max(h1, w1), 1.0)
        scale2 = min(resize_max / max(h2, w2), 1.0)

        if scale1 < 1.0:
            gray1 = cv2.resize(gray1, None, fx=scale1, fy=scale1)
        if scale2 < 1.0:
            gray2 = cv2.resize(gray2, None, fx=scale2, fy=scale2)

        # Ensure dimensions are divisible by 8 (LoFTR requirement)
        gray1 = self._pad_to_divisible(gray1, 8)
        gray2 = self._pad_to_divisible(gray2, 8)

        # To torch tensor [1, 1, H, W]
        tensor1 = torch.from_numpy(gray1).float() / 255.0
        tensor1 = tensor1.unsqueeze(0).unsqueeze(0).to(self.device)
        tensor2 = torch.from_numpy(gray2).float() / 255.0
        tensor2 = tensor2.unsqueeze(0).unsqueeze(0).to(self.device)

        # Run LoFTR
        with torch.no_grad():
            input_dict = {"image0": tensor1, "image1": tensor2}
            result = self.matcher(input_dict)

        pts1 = result["keypoints0"].cpu().numpy()
        pts2 = result["keypoints1"].cpu().numpy()
        confidences = result["confidence"].cpu().numpy()

        # Scale points back to original resolution
        if scale1 < 1.0:
            pts1 /= scale1
        if scale2 < 1.0:
            pts2 /= scale2

        # Filter by confidence
        mask = confidences >= confidence_threshold
        pts1 = pts1[mask]
        pts2 = pts2[mask]
        confidences = confidences[mask]

        # Limit number of keypoints (keep highest confidence)
        if len(pts1) > max_keypoints:
            indices = np.argsort(confidences)[::-1][:max_keypoints]
            pts1 = pts1[indices]
            pts2 = pts2[indices]
            confidences = confidences[indices]

        logger.info(f"LoFTR: {len(pts1)} matches (conf >= {confidence_threshold})")
        return pts1, pts2, confidences

    @staticmethod
    def _pad_to_divisible(img: np.ndarray, divisor: int) -> np.ndarray:
        """Pad image so dimensions are divisible by divisor."""
        h, w = img.shape[:2]
        new_h = ((h + divisor - 1) // divisor) * divisor
        new_w = ((w + divisor - 1) // divisor) * divisor
        if new_h != h or new_w != w:
            padded = np.zeros((new_h, new_w), dtype=img.dtype)
            padded[:h, :w] = img
            return padded
        return img


class SIFTMatcher:
    """
    Classical SIFT feature detector + FLANN matcher.
    Robust fallback when GPU/kornia is unavailable.
    """

    def __init__(self, n_features: int = 5000, n_octave_layers: int = 3):
        self.sift = cv2.SIFT_create(
            nfeatures=n_features,
            nOctaveLayers=n_octave_layers,
        )
        # FLANN parameters for SIFT
        index_params = dict(algorithm=1, trees=5)  # FLANN_INDEX_KDTREE
        search_params = dict(checks=100)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    def match(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        ratio_threshold: float = 0.7,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Detect and match SIFT features using Lowe's ratio test.

        Returns:
            (pts1, pts2, distances) — matched point coordinates and distances
        """
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        kp1, des1 = self.sift.detectAndCompute(gray1, None)
        kp2, des2 = self.sift.detectAndCompute(gray2, None)

        if des1 is None or des2 is None or len(des1) < 2 or len(des2) < 2:
            logger.warning("Insufficient features detected")
            return np.array([]), np.array([]), np.array([])

        # KNN matching + Lowe's ratio test
        matches = self.flann.knnMatch(des1, des2, k=2)

        good_matches = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < ratio_threshold * n.distance:
                    good_matches.append(m)

        if not good_matches:
            logger.warning("No good matches found (ratio test)")
            return np.array([]), np.array([]), np.array([])

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
        distances = np.float32([m.distance for m in good_matches])

        logger.info(f"SIFT: {len(pts1)} matches (ratio={ratio_threshold})")
        return pts1, pts2, distances


class HybridMatcher:
    """
    Hybrid matcher: tries LoFTR first, falls back to SIFT if unavailable or fails.
    """

    def __init__(self, prefer_loftr: bool = True, device: Optional[str] = None):
        self._loftr: Optional[LoFTRMatcher] = None
        self._sift = SIFTMatcher()
        self._prefer_loftr = prefer_loftr

        if prefer_loftr and _HAS_KORNIA:
            try:
                self._loftr = LoFTRMatcher(device=device)
            except Exception as e:
                logger.warning(f"Failed to init LoFTR: {e}. Using SIFT fallback.")

    @property
    def method_name(self) -> str:
        if self._loftr is not None:
            return "LoFTR"
        return "SIFT"

    def match(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Match features between two images.

        Returns:
            (pts1, pts2) — matched point coordinates in original image space
        """
        if self._loftr is not None:
            try:
                pts1, pts2, conf = self._loftr.match(img1, img2)
                if len(pts1) >= 4:
                    return pts1, pts2
                logger.warning(f"LoFTR returned only {len(pts1)} matches, trying SIFT")
            except Exception as e:
                logger.warning(f"LoFTR failed: {e}, falling back to SIFT")

        # Fallback to SIFT
        pts1, pts2, _ = self._sift.match(img1, img2)
        return pts1, pts2
