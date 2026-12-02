import argparse
from pathlib import Path

import cv2

from app.services.segmentation import segment_road_damage

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run road damage segmentation.")
    parser.add_argument(
        "image", nargs="?", default="road1.jpg", help="file in sample_images/"
    )
    args = parser.parse_args()

    input_path = ROOT / "sample_images" / args.image
    output_dir = ROOT / "sample_images" / "results"
    output_dir.mkdir(exist_ok=True)

    image = cv2.imread(str(input_path))
    if image is None:
        raise SystemExit(f"Could not read image: {input_path}")

    result = segment_road_damage(image)

    stem = input_path.stem
    cv2.imwrite(str(output_dir / f"{stem}_overlay.png"), result.overlay)
    cv2.imwrite(str(output_dir / f"{stem}_cracks.png"), result.crack_mask)
    cv2.imwrite(str(output_dir / f"{stem}_potholes.png"), result.pothole_mask)

    print(f"Cracks:   {result.crack_percent:.2f}% of the image")
    print(f"Potholes: {result.pothole_percent:.2f}% of the image")
    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    main()
