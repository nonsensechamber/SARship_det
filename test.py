"""
COCO Annotation Visualizer: draw bounding boxes from a COCO JSON on images.

Usage:
    python test.py --coco_json /path/to/annotations.json --image_dir /path/to/images
    python test.py --coco_json /path/to/annotations.json --image_dir /path/to/images --show_all
"""

import os
import json
import argparse
import cv2
import matplotlib.pyplot as plt


def load_coco_annotations(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    id2filename = {img['id']: img['file_name'] for img in coco['images']}
    id2category = {cat['id']: cat['name'] for cat in coco['categories']}

    image_annotations = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        bbox = ann['bbox']
        category = id2category[ann['category_id']]

        if img_id not in image_annotations:
            image_annotations[img_id] = []
        image_annotations[img_id].append((bbox, category))

    return id2filename, image_annotations


def draw_coco_annotations(image_dir, image_name, annotations):
    image_path = os.path.join(image_dir, image_name)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Warning: cannot read {image_path}")
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for bbox, label in annotations:
        x, y, w, h = map(int, bbox)
        cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 1)

    return image


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Visualize COCO-format bounding box annotations"
    )
    parser.add_argument("--coco_json", required=True,
                        help="Path to COCO JSON annotation file")
    parser.add_argument("--image_dir", required=True,
                        help="Directory containing the images")
    parser.add_argument("--show_all", action="store_true",
                        help="Show all images (default: only first)")
    args = parser.parse_args()

    id2filename, image_annotations = load_coco_annotations(args.coco_json)
    print(f"Loaded {len(image_annotations)} annotated images from {args.coco_json}")

    for img_id, anns in image_annotations.items():
        img = draw_coco_annotations(args.image_dir, id2filename[img_id], anns)
        if img is not None:
            plt.imshow(img)
            plt.axis('off')
            plt.show()
        if not args.show_all:
            print("Showing first image only. Use --show_all to view all.")
            break
