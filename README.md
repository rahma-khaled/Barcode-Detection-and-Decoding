# Barcode Detection and Decoding

Real-time barcode detection and decoding using classical image processing (OpenCV) and the ZBar library (`pyzbar`). This repository extends the static-image approach from [pyxploiter/Barcode-Detection-and-Decoding](https://github.com/pyxploiter/Barcode-Detection-and-Decoding) with a live camera scanner, rotation correction, and a simple product lookup layer.

**Author:** [rahma-khaled](https://github.com/rahma-khaled)

## Overview

The project has two main parts:

1. **Static detection** (`detect_barcode_opencv.py`) — locates a barcode region in a single image using gradient filtering, thresholding, morphology, and contour analysis.
2. **Live scanner** (`advanced_barcode_scanner.py`) — captures video from the device camera (built-in laptop or phone camera via index `0`), decodes barcodes with `pyzbar`, optionally deskews tilted regions using `cv2.minAreaRect()`, and displays product information on the video feed.

## Requirements

- Python 3.8+
- Device camera with driver access (default index `0`)
- Windows: DirectShow backend is used automatically for stable capture

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Live scanner (main deliverable)

```bash
python advanced_barcode_scanner.py
```

| Argument | Description |
|----------|-------------|
| `-c`, `--camera` | Camera device index (default: `0` = primary camera) |
| `--scale` | Internal resize factor for detection (default: `0.65`) |
| `--debug` | Show `minAreaRect` angle and deskew values on screen |

Press `q` in the video window to exit.

**Scanning tips:** keep the barcode 20–30 cm from the camera, center it in the on-screen guide rectangle, hold steady until focus settles, and reduce glare on reflective packaging.

### Static image detection (original method)

```bash
python detect_barcode_opencv.py --image path/to/image.jpg
```

Optional: `--show 1` to display intermediate processing steps.

## Mock product database

Decoded barcode strings are matched against a dictionary in `advanced_barcode_scanner.py`:

| Barcode | Product | Price |
|---------|---------|-------|
| `622100012345` | Milk | 30 EGP |
| `123456789` | Tech Notebook | 150 EGP |
| `6223013531611` | Voltaren Emulgel | 95 EGP |

A successful decode with no dictionary entry shows **Unknown Product** on the HUD.

## Processing pipeline

**Detection (OpenCV)**

- Convert frame to grayscale (optionally downscaled for speed)
- Scharr gradients; emphasize horizontal structure (`grad_x - grad_y`)
- Blur, threshold (Otsu with fallback), morphological close/erode/dilate
- Largest valid contour → `minAreaRect` → bounding quadrilateral

**Decoding (pyzbar)**

- Attempt decode on the full frame and on several crops (center, lower, lower-right, ROI)
- Preprocessing variants: CLAHE, sharpening, adaptive threshold, bilateral filter for glare
- Upscale small regions; retry at 90°/180°/270° when needed
- Restrict symbologies to retail formats (EAN, UPC, Code128, Code39, QR) to reduce false triggers

**Deskewing**

- Read rotation from `minAreaRect`
- Apply inverse rotation with `getRotationMatrix2D` and `warpAffine` on the ROI before decode

**Output**

- Green outline: decode geometry from `pyzbar`
- Cyan outline: classical detection only (no decode yet)
- HUD: product name, symbology, raw data, decode path

## Repository layout

```
.
├── advanced_barcode_scanner.py   # Real-time camera scanner
├── detect_barcode_opencv.py      # Static-image detection
├── barcode_detect_and_decode.py  # Legacy zbar sample
├── requirements.txt
├── imgs/                         # Methodology and result figures
└── README.md
```

## References

- Original detection concept: [pyxploiter/Barcode-Detection-and-Decoding](https://github.com/pyxploiter/Barcode-Detection-and-Decoding)
- OpenCV: https://opencv.org/
- pyzbar (ZBar): https://github.com/NaturalHistoryMuseum/pyzbar
