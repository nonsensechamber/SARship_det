"""
YOLO2COCO: Convert YOLO-format labels to COCO JSON annotation format.

Usage:
    python YOLO2COCO.py --image_dir /path/to/images --label_dir /path/to/labels \
                        --output annotations.json --img_width 512 --img_height 512 \
                        --categories ship
"""

import os
import json
import argparse
from PIL import Image


def yolo_to_coco_bbox(x_center, y_center, w, h, img_width, img_height):
    """Convert YOLO normalized bbox to COCO absolute [x_min, y_min, width, height]."""
    x_min = (x_center - w / 2) * img_width
    y_min = (y_center - h / 2) * img_height
    width = w * img_width
    height = h * img_height
    return [x_min, y_min, width, height]


def convert(image_dir, label_dir, output_json, img_width, img_height,
            categories, img_ext=".jpg"):
    images = []
    annotations = []
    annotation_id = 1
    image_id = 1

    for filename in sorted(os.listdir(label_dir)):
        if not filename.endswith(".txt"):
            continue

        image_filename = filename.replace(".txt", img_ext)
        image_path = os.path.join(image_dir, image_filename)

        # Try to read actual image dimensions if file exists
        if os.path.exists(image_path):
            try:
                with Image.open(image_path) as im:
                    width, height = im.size
            except Exception:
                width, height = img_width, img_height
        else:
            width, height = img_width, img_height

        images.append({
            "file_name": image_filename,
            "height": height,
            "width": width,
            "id": image_id
        })

        label_path = os.path.join(label_dir, filename)
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
                bbox = yolo_to_coco_bbox(x_center, y_center, w, h, width, height)
                area = bbox[2] * bbox[3]

                annotations.append({
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": class_id,
                    "bbox": [round(coord, 2) for coord in bbox],
                    "area": round(area, 2),
                    "iscrowd": 0
                })
                annotation_id += 1

        image_id += 1

    coco_format = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    with open(output_json, "w") as f:
        json.dump(coco_format, f, indent=4)

    print(f"Conversion complete: {image_id - 1} images, "
          f"{annotation_id - 1} annotations -> {output_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert YOLO-format labels to COCO JSON format"
    )
    parser.add_argument("--image_dir", required=True,
                        help="Directory containing images")
    parser.add_argument("--label_dir", required=True,
                        help="Directory containing YOLO .txt labels")
    parser.add_argument("--output", default="annotations.json",
                        help="Output COCO JSON path (default: annotations.json)")
    parser.add_argument("--img_width", type=int, default=512,
                        help="Default image width if file not readable (default: 512)")
    parser.add_argument("--img_height", type=int, default=512,
                        help="Default image height if file not readable (default: 512)")
    parser.add_argument("--img_ext", default=".jpg",
                        help="Image file extension (default: .jpg)")
    parser.add_argument("--categories", nargs="+", default=["ship"],
                        help="Category names (default: ship)")

    args = parser.parse_args()

    categories = [
        {"id": i, "name": name}
        for i, name in enumerate(args.categories)
    ]

    convert(
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        output_json=args.output,
        img_width=args.img_width,
        img_height=args.img_height,
        categories=categories,
        img_ext=args.img_ext,
    )
