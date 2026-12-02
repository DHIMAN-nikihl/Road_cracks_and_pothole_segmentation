from pathlib import Path

import cv2

# --- Paths -----------------------------------------------------------
# This file is backend/scripts/explore_steps.py, so parents[2] is the project root.
ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = ROOT / "sample_images" / "road1.jpg"
OUTPUT_DIR = ROOT / "sample_images" / "steps"
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Load ------------------------------------------------------------
image = cv2.imread(str(INPUT_PATH))
if image is None:
    raise SystemExit(f"Could not read image: {INPUT_PATH}")

# --- Step 1: resize (longest side = 800 px) --------------------------
height, width = image.shape[:2]
scale = 800 / max(height, width)
if scale < 1:
    image = cv2.resize(
        image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
    )
cv2.imwrite(str(OUTPUT_DIR / "1_resized.png"), image)

# --- Step 2: grayscale -----------------------------------------------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imwrite(str(OUTPUT_DIR / "2_gray.png"), gray)

# --- Step 3: blur ----------------------------------------------------
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
cv2.imwrite(str(OUTPUT_DIR / "3_blurred.png"), blurred)

# --- Step 4: black-hat (bring out thin dark lines) -------------------
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
blackhat = cv2.morphologyEx(blurred, cv2.MORPH_BLACKHAT, kernel)
cv2.imwrite(str(OUTPUT_DIR / "4_blackhat.png"), blackhat)

# --- Step 5: threshold (Otsu picks the cutoff automatically) ---------
_, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
cv2.imwrite(str(OUTPUT_DIR / "5_threshold.png"), mask)

# --- Step 6: clean up (remove specks, then close small gaps) ---------
small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel)
clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, small_kernel)
cv2.imwrite(str(OUTPUT_DIR / "6_clean.png"), clean)

# --- Step 7: overlay in red ------------------------------------------
overlay = image.copy()
overlay[clean > 0] = (0, 0, 255)  # OpenCV uses BGR order, so this is red
result = cv2.addWeighted(image, 0.6, overlay, 0.4, 0)
cv2.imwrite(str(OUTPUT_DIR / "7_overlay.png"), result)

damage_percent = 100 * (clean > 0).sum() / clean.size
print(f"Done. Damaged area: {damage_percent:.2f}% of the image")
