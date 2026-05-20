#!/usr/bin/env python3
"""
advanced_barcode_scanner.py
----------------------------
Production-oriented real-time barcode scanner using the device camera.

Extends classical OpenCV detection (Scharr gradients, blur, threshold,
morphology, contours, minAreaRect) with pyzbar decoding, rotation-based
deskewing from minAreaRect, and a mock product lookup HUD.

Dependencies:
    pip install opencv-python numpy pyzbar
    Linux/macOS may require zbar shared libs (e.g. libzbar0); Windows wheels
    often bundle required binaries.

Press 'q' in the video window to quit gracefully.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import cv2
except ImportError as exc:  # pragma: no cover - import guard
    print("OpenCV (cv2) is required. Install with: pip install opencv-python", file=sys.stderr)
    raise SystemExit(1) from exc

try:
    from pyzbar import pyzbar
    from pyzbar.pyzbar import ZBarSymbol

    _DECODE_SYMBOLS = [
        ZBarSymbol.EAN13,
        ZBarSymbol.EAN8,
        ZBarSymbol.UPCA,
        ZBarSymbol.UPCE,
        ZBarSymbol.CODE128,
        ZBarSymbol.CODE39,
        ZBarSymbol.QRCODE,
    ]
except ImportError:  # pragma: no cover - optional at import time
    pyzbar = None  # type: ignore[assignment]
    _DECODE_SYMBOLS = None  # type: ignore[assignment]

# -----------------------------------------------------------------------------
# Mock product database (simulated backend lookup)
# Keys must match decoded barcode strings exactly for a hit.
# -----------------------------------------------------------------------------
MOCK_PRODUCT_DB: Dict[str, Dict[str, str]] = {
    "622100012345": {"name": "Milk", "price": "30 EGP"},
    "123456789": {"name": "Tech Notebook", "price": "150 EGP"},
    "6223013531611": {"name": "Voltaren Emulgel", "price": "95 EGP"},
}


@dataclass
class DetectionResult:
    """Holds one frame's best-effort detection + decode metadata."""

    contour: Optional[np.ndarray] = None
    rect: Optional[Tuple[Tuple[float, float], Tuple[float, float], float]] = None
    box_points: Optional[np.ndarray] = None  # (4, 2) int32, image coords
    decoded_text: str = ""
    symbology: str = ""
    product_name: str = ""
    product_price: str = ""
    deskew_angle_deg: float = 0.0
    decode_source: str = ""  # "deskewed_roi" | "full_frame" | ""
    # Optional polygon from pyzbar (full-frame decode) when classical box is missing
    decode_polygon: Optional[np.ndarray] = None  # (N, 2) int32


class AdvancedBarcodeScanner:
    """
    Real-time pipeline: classical region proposal + optional deskew + pyzbar.

    The real-time loop pulls BGR frames, runs ``process_frame`` (detection +
    decode), draws HUD, and shows the result until the user presses 'q'.
    """

    def __init__(
        self,
        camera_index: int = 0,
        process_scale: float = 0.65,
        min_contour_area_ratio: float = 0.015,
        morph_kernel: Tuple[int, int] = (21, 7),
        binary_threshold: int = 180,
        roi_padding_ratio: float = 0.15,
        decode_upscale_min_width: int = 720,
        show_debug_hud: bool = False,
    ) -> None:
        self.camera_index = camera_index
        self.process_scale = process_scale
        self.min_contour_area_ratio = min_contour_area_ratio
        self.morph_kernel = morph_kernel
        self.binary_threshold = binary_threshold
        self.roi_padding_ratio = roi_padding_ratio
        self.decode_upscale_min_width = decode_upscale_min_width
        self.show_debug_hud = show_debug_hud
        self._cap: Optional[cv2.VideoCapture] = None
        self._logger = logging.getLogger(self.__class__.__name__)
        self._last_decode: Optional[DetectionResult] = None
        self._last_decode_ttl: int = 0

    # ------------------------------------------------------------------
    # Camera lifecycle
    # ------------------------------------------------------------------
    def open_camera(self) -> cv2.VideoCapture:
        """Open the device camera; raises RuntimeError on failure."""
        # MSMF often fails to grab frames on Windows; DirectShow is more reliable.
        if sys.platform == "win32":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera index {self.camera_index}. "
                "Check device permissions, drivers, or try another index (1, 2, ...)."
            )
        # Prefer a stable size where supported (best-effort).
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self._cap = cap
        return cap

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Classical detection (gradient emphasis on vertical barcode edges)
    # ------------------------------------------------------------------
    def detect_barcode_region(
        self, frame_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple], Optional[np.ndarray]]:
        """
        Returns (largest_contour, minAreaRect, box_points) in *full-frame*
        coordinates, or Nones if nothing plausible is found.

        Uses Scharr gradients (stronger edge response than 3x3 Sobel) and the
        same structural idea as the original repo: emphasize x-gradients,
        threshold, close, erode/dilate, then take the largest contour.
        """
        h, w = frame_bgr.shape[:2]
        small = cv2.resize(
            frame_bgr,
            (int(w * self.process_scale), int(h * self.process_scale)),
            interpolation=cv2.INTER_AREA,
        )
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        grad_x = cv2.Scharr(gray, ddepth=cv2.CV_32F, dx=1, dy=0)
        grad_y = cv2.Scharr(gray, ddepth=cv2.CV_32F, dx=0, dy=1)
        gradient = cv2.subtract(grad_x, grad_y)
        gradient = cv2.convertScaleAbs(gradient)

        blurred = cv2.blur(gradient, (3, 3))
        # Otsu adapts to scene lighting; fixed threshold was too strict for live video.
        otsu_val, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if otsu_val < self.binary_threshold:
            _, thresh = cv2.threshold(blurred, self.binary_threshold, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.morph_kernel)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        closed = cv2.erode(closed, None, iterations=2)
        closed = cv2.dilate(closed, None, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, None

        min_area = (small.shape[0] * small.shape[1]) * self.min_contour_area_ratio
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        if not contours:
            return None, None, None

        best = max(contours, key=cv2.contourArea)
        rect = cv2.minAreaRect(best)
        box = cv2.boxPoints(rect)
        box = np.rint(box).astype(np.int32)

        # Map geometry back to full-resolution frame coordinates
        inv_s = 1.0 / self.process_scale
        best_full = (best.astype(np.float32) * inv_s).astype(np.int32)
        center = (rect[0][0] * inv_s, rect[0][1] * inv_s)
        size = (rect[1][0] * inv_s, rect[1][1] * inv_s)
        angle = rect[2]
        rect_full: Tuple[Tuple[float, float], Tuple[float, float], float] = (center, size, angle)

        box_full = np.rint(box.astype(np.float32) * inv_s).astype(np.int32)
        return best_full, rect_full, box_full

    # ------------------------------------------------------------------
    # Deskew using minAreaRect angle (rotation correction)
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_min_area_rect_angle(rect: Tuple[Tuple[float, float], Tuple[float, float], float]) -> float:
        """
        OpenCV's minAreaRect angle is tied to which side is "width"; normalize
        so we rotate the ROI to cancel tilt for decoding.

        Reference: OpenCV returns angle in (-90, 0] tied to rectangle sides;
        swapping width/height when width < height stabilizes interpretation.
        """
        (_, _), (rw, rh), angle = rect
        if rw < rh:
            return angle + 90.0
        return angle

    def deskew_roi(self, roi_bgr: np.ndarray, rect_in_roi: Tuple[Tuple[float, float], Tuple[float, float], float]) -> Tuple[np.ndarray, float]:
        """
        Rotate *roi_bgr* about the minAreaRect center so the barcode is upright.

        Returns (deskewed_bgr, applied_rotation_deg). Positive rotation follows
        OpenCV's getRotationMatrix2D convention (counter-clockwise).
        """
        (cx, cy), _, _ = rect_in_roi
        tilt = self._normalize_min_area_rect_angle(rect_in_roi)
        # Rotate opposite tilt to axis-align the region of interest
        rotation = -tilt

        h, w = roi_bgr.shape[:2]
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), rotation, 1.0)
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])
        nW = int((h * sin) + (w * cos))
        nH = int((h * cos) + (w * sin))
        M[0, 2] += (nW / 2) - cx
        M[1, 2] += (nH / 2) - cy
        warped = cv2.warpAffine(roi_bgr, M, (nW, nH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return warped, rotation

    def _extract_padded_roi(
        self, frame_bgr: np.ndarray, box_points: np.ndarray
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[Tuple[float, float], Tuple[float, float], float]]:
        """Axis-aligned crop around rotated box, with padding; rect shifted into ROI coords."""
        x, y, bw, bh = cv2.boundingRect(box_points)
        pad_x = int(bw * self.roi_padding_ratio)
        pad_y = int(bh * self.roi_padding_ratio)
        H, W = frame_bgr.shape[:2]
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(W, x + bw + pad_x)
        y1 = min(H, y + bh + pad_y)
        roi = frame_bgr[y0:y1, x0:x1].copy()
        if roi.size == 0:
            return roi, (x0, y0, x1 - x0, y1 - y0), ((0.0, 0.0), (0.0, 0.0), 0.0)

        rect = cv2.minAreaRect(box_points.astype(np.float32))
        (cx, cy), wh, ang = rect
        rect_in_roi: Tuple[Tuple[float, float], Tuple[float, float], float] = (
            (cx - x0, cy - y0),
            wh,
            ang,
        )
        return roi, (x0, y0, x1 - x0, y1 - y0), rect_in_roi

    # ------------------------------------------------------------------
    # Decoding + mock DB
    # ------------------------------------------------------------------
    @staticmethod
    def lookup_product(barcode_data: str) -> Tuple[str, str]:
        entry = MOCK_PRODUCT_DB.get(barcode_data.strip())
        if not entry:
            return "", ""
        return entry.get("name", ""), entry.get("price", "")

    def decode_barcodes(self, gray_u8: np.ndarray) -> List[Any]:
        if pyzbar is None:
            return []
        if gray_u8.ndim != 2:
            raise ValueError("decode_barcodes expects a single-channel uint8 image.")
        if _DECODE_SYMBOLS is not None:
            return list(pyzbar.decode(gray_u8, symbols=_DECODE_SYMBOLS))
        return list(pyzbar.decode(gray_u8))

    def _upscale_for_decode(self, gray: np.ndarray) -> np.ndarray:
        """pyzbar needs enough bar width; upscale small crops from the camera frame."""
        h, w = gray.shape[:2]
        if w >= self.decode_upscale_min_width:
            return gray
        scale = self.decode_upscale_min_width / max(w, 1)
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def _gray_variants(self, gray: np.ndarray) -> List[np.ndarray]:
        """Several preprocessed views — live video rarely works with plain grayscale only."""
        gray = self._upscale_for_decode(gray)
        variants = [gray]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        variants.append(clahe.apply(gray))
        # Sharpen (unsharp mask) — helps soft camera focus
        blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
        sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
        variants.append(sharp)
        # Adaptive threshold copy (pyzbar accepts 8-bit single channel)
        adapt = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
        )
        variants.append(adapt)
        # Glare on glossy packaging (common on medicine boxes)
        variants.append(cv2.bilateralFilter(gray, 5, 50, 50))
        return variants

    @staticmethod
    def _symbol_to_result(sym: Any, source: str) -> DetectionResult:
        out = DetectionResult()
        out.decoded_text = sym.data.decode("utf-8", errors="replace")
        out.symbology = sym.type
        out.product_name, out.product_price = AdvancedBarcodeScanner.lookup_product(out.decoded_text)
        out.decode_source = source
        poly = getattr(sym, "polygon", None)
        if poly and len(poly) >= 3:
            out.decode_polygon = np.array([(int(p.x), int(p.y)) for p in poly], dtype=np.int32)
        else:
            r = getattr(sym, "rect", None)
            if r is not None:
                l, t, rw, rh = int(r.left), int(r.top), int(r.width), int(r.height)
                out.decode_polygon = np.array(
                    [[l, t], [l + rw, t], [l + rw, t + rh], [l, t + rh]],
                    dtype=np.int32,
                )
        return out

    @staticmethod
    def _rotate_gray(gray: np.ndarray, angle_deg: float) -> np.ndarray:
        h, w = gray.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
        return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _collect_scan_regions(
        self, frame_bgr: np.ndarray, box: Optional[np.ndarray]
    ) -> List[Tuple[str, np.ndarray, int, int]]:
        """Multiple crops — barcodes on packaging are often small / in the lower area."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        specs: List[Tuple[str, int, int, int, int]] = [
            ("full_frame", 0, 0, h, w),
            ("center", int(h * 0.12), int(w * 0.12), int(h * 0.88), int(w * 0.88)),
            ("lower_center", int(h * 0.40), int(w * 0.12), h, int(w * 0.88)),
            ("lower_right", int(h * 0.45), int(w * 0.30), h, w),
        ]
        regions: List[Tuple[str, np.ndarray, int, int]] = []
        for name, y0, x0, y1, x1 in specs:
            crop = gray[y0:y1, x0:x1]
            if crop.size > 0:
                regions.append((name, crop, x0, y0))
        if box is not None:
            roi_bgr, (rx, ry, rw, rh), _ = self._extract_padded_roi(frame_bgr, box)
            if roi_bgr.size > 0:
                g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
                regions.append(("roi", g, rx, ry))
                rh_g = g.shape[0]
                if rh_g > 50:
                    y_off = ry + int(rh_g * 0.45)
                    regions.append(("roi_bottom", g[int(rh_g * 0.45) :, :], rx, y_off))
        return regions

    def _try_decode_gray(
        self, gray: np.ndarray, source: str, offset_x: int = 0, offset_y: int = 0
    ) -> Optional[DetectionResult]:
        variants = self._gray_variants(gray)
        for variant in variants:
            decoded = self.decode_barcodes(variant)
            if decoded:
                hit = self._symbol_to_result(decoded[0], source)
                if hit.decode_polygon is not None and (offset_x or offset_y):
                    hit.decode_polygon[:, 0] += offset_x
                    hit.decode_polygon[:, 1] += offset_y
                return hit
        base = variants[1] if len(variants) > 1 else variants[0]
        for angle in (90, 180, 270):
            rotated = self._rotate_gray(base, angle)
            decoded = self.decode_barcodes(rotated)
            if decoded:
                hit = self._symbol_to_result(decoded[0], f"{source}_rot{angle}")
                if hit.decode_polygon is not None and (offset_x or offset_y):
                    hit.decode_polygon[:, 0] += offset_x
                    hit.decode_polygon[:, 1] += offset_y
                return hit
        return None

    def process_frame(self, frame_bgr: np.ndarray) -> DetectionResult:
        """
        Full pipeline: pyzbar on full frame (most reliable live) + ROI/deskew attempts,
        then classical box for HUD when decode geometry is missing.
        """
        out = DetectionResult()
        if pyzbar is None:
            return out

        contour, rect, box = self.detect_barcode_region(frame_bgr)
        out.contour = contour
        out.rect = rect
        out.box_points = box

        # 1) Multi-region decode (barcode often small / bottom of frame — like product boxes)
        for region_name, gray_crop, ox, oy in self._collect_scan_regions(frame_bgr, box):
            hit = self._try_decode_gray(gray_crop, region_name, offset_x=ox, offset_y=oy)
            if hit is not None:
                hit.contour = out.contour
                hit.rect = out.rect
                hit.box_points = out.box_points
                self._last_decode = hit
                self._last_decode_ttl = 12
                return hit

        # 2) Deskewed ROI (classical DIP path)
        if box is not None and rect is not None:
            roi_bgr, _, rect_in_roi = self._extract_padded_roi(frame_bgr, box)
            if roi_bgr.size > 0:
                deskewed, applied_angle = self.deskew_roi(roi_bgr, rect_in_roi)
                out.deskew_angle_deg = applied_angle
                gray_deskew = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
                hit = self._try_decode_gray(gray_deskew, "deskewed_roi")
                if hit is not None:
                    hit.contour = out.contour
                    hit.rect = out.rect
                    hit.box_points = out.box_points
                    hit.deskew_angle_deg = applied_angle
                    self._last_decode = hit
                    self._last_decode_ttl = 12
                    return hit

        # 3) Brief hold so HUD does not flicker when one frame fails
        if self._last_decode is not None and self._last_decode_ttl > 0:
            self._last_decode_ttl -= 1
            held = DetectionResult(
                contour=out.contour,
                rect=out.rect,
                box_points=out.box_points,
                decoded_text=self._last_decode.decoded_text,
                symbology=self._last_decode.symbology,
                product_name=self._last_decode.product_name,
                product_price=self._last_decode.product_price,
                deskew_angle_deg=out.deskew_angle_deg,
                decode_source=self._last_decode.decode_source + "_held",
                decode_polygon=self._last_decode.decode_polygon,
            )
            return held

        return out

    # ------------------------------------------------------------------
    # HUD
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_multiline_text(
        img: np.ndarray,
        lines: List[str],
        origin: Tuple[int, int],
        color: Tuple[int, int, int] = (0, 255, 0),
        scale: float = 0.55,
        thickness: int = 2,
        line_gap: int = 18,
    ) -> None:
        x, y = origin
        font = cv2.FONT_HERSHEY_SIMPLEX
        for i, line in enumerate(lines):
            y_line = y - i * line_gap
            cv2.putText(img, line, (x, y_line), font, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _draw_scan_guide(frame_bgr: np.ndarray) -> None:
        """Target zone — user should place the barcode inside this rectangle."""
        h, w = frame_bgr.shape[:2]
        x1, y1 = int(w * 0.12), int(h * 0.38)
        x2, y2 = int(w * 0.88), int(h * 0.82)
        overlay = frame_bgr.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 80, 255), 2)
        cv2.addWeighted(overlay, 0.25, frame_bgr, 0.75, 0, frame_bgr)
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (120, 120, 255), 2)
        cv2.putText(
            frame_bgr,
            "Align barcode here",
            (x1 + 8, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 255),
            1,
            cv2.LINE_AA,
        )

    def draw_overlay(self, frame_bgr: np.ndarray, det: DetectionResult) -> None:
        """Draw bounding geometry and HUD strings."""
        hud_lines: List[str] = []

        if not det.decoded_text:
            self._draw_scan_guide(frame_bgr)

        # Prefer pyzbar's true barcode outline over classical contour (often wrong on live video)
        if det.decode_polygon is not None:
            cv2.polylines(frame_bgr, [det.decode_polygon], isClosed=True, color=(0, 255, 0), thickness=2)
            top_center_x = int(np.mean(det.decode_polygon[:, 0]))
            top_center_y = int(np.min(det.decode_polygon[:, 1]))
        elif det.box_points is not None:
            cv2.drawContours(frame_bgr, [det.box_points], -1, (0, 200, 255), 2)
            top_center_x = int(np.mean(det.box_points[:, 0]))
            top_center_y = int(np.min(det.box_points[:, 1]))
        else:
            top_center_x, top_center_y = frame_bgr.shape[1] // 2, 40

        if pyzbar is None:
            hud_lines = ["pyzbar not installed — pip install pyzbar"]
            self._draw_multiline_text(frame_bgr, hud_lines, (10, 60), color=(0, 165, 255))
            return

        if det.decoded_text:
            # First list item is drawn nearest the box; later items stack upward (smaller y).
            if det.product_name:
                hud_lines.append(f"Product: {det.product_name} ({det.product_price})")
            else:
                hud_lines.append("Product: Unknown Product")
            hud_lines.append(f"Type: {det.symbology}")
            hud_lines.append(f"Data: {det.decoded_text}")
            if det.decode_source:
                hud_lines.append(f"(via {det.decode_source})")
        else:
            hud_lines.append("Scanning... put barcode in purple box")
            hud_lines.append("Too close = blurry! Hold box 20-30 cm away")
            hud_lines.append("Fill the box with barcode only, wait for focus")

        if self.show_debug_hud and det.rect is not None:
            _, _, raw_ang = det.rect
            hud_lines.append(f"minAreaRect raw angle: {raw_ang:.1f} deg")
        if self.show_debug_hud and det.deskew_angle_deg:
            hud_lines.append(f"deskew applied: {det.deskew_angle_deg:.1f} deg")

        # Draw above the box: stack lines upward from anchor
        anchor = (max(10, top_center_x - 180), max(40, top_center_y - 10))
        self._draw_multiline_text(frame_bgr, hud_lines, anchor, color=(0, 255, 0))

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Blocking main loop until user presses 'q' or an error occurs."""
        logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

        if pyzbar is None:
            self._logger.error("pyzbar is not installed. Run: pip install pyzbar")
            # Still open a window with guidance if camera works
        try:
            cap = self.open_camera()
        except RuntimeError as exc:
            self._logger.error("%s", exc)
            raise

        window = "Advanced Barcode Scanner — press 'q' to quit"
        self._logger.info("Stream started. Press 'q' in the window to exit.")

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    self._logger.warning("Frame grab failed; stopping loop.")
                    break

                det = self.process_frame(frame)
                self.draw_overlay(frame, det)
                cv2.putText(
                    frame,
                    "q: quit",
                    (10, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    self._logger.info("Quit requested by user.")
                    break
        except KeyboardInterrupt:
            self._logger.info("Interrupted by user (Ctrl+C).")
        finally:
            self.release()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Real-time advanced barcode scanner (device camera).")
    parser.add_argument("-c", "--camera", type=int, default=0, help="Camera device index (default: 0).")
    parser.add_argument(
        "--scale",
        type=float,
        default=0.65,
        help="Internal processing scale for speed (default: 0.65).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show DIP debug lines (minAreaRect angle, deskew) on the HUD.",
    )
    args = parser.parse_args()

    scanner = AdvancedBarcodeScanner(
        camera_index=args.camera,
        process_scale=args.scale,
        show_debug_hud=args.debug,
    )
    try:
        scanner.run()
    except RuntimeError:
        sys.exit(2)


if __name__ == "__main__":
    main()
