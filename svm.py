import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score
from joblib import dump, load

def load_dataset_and_extract_hog(ships_dir, nons_dir, patch_size=(64, 64), 
                                 orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    X = []
    y = []
    # 正样本
    for fname in os.listdir(ships_dir):
        fpath = os.path.join(ships_dir, fname)
        if not (fname.lower().endswith('.png') or fname.lower().endswith('.jpg') or fname.lower().endswith('.jpeg')):
            continue
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_resized = cv2.resize(img, patch_size, interpolation=cv2.INTER_LINEAR)
        hog_feat = hog(
            img_resized,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm='L2-Hys',
            transform_sqrt=True
        )
        X.append(hog_feat)
        y.append(1)

    # 负样本
    for fname in os.listdir(nons_dir):
        fpath = os.path.join(nons_dir, fname)
        if not (fname.lower().endswith('.png') or fname.lower().endswith('.jpg') or fname.lower().endswith('.jpeg')):
            continue
        img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        img_resized = cv2.resize(img, patch_size, interpolation=cv2.INTER_LINEAR)
        hog_feat = hog(
            img_resized,
            orientations=orientations,
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            block_norm='L2-Hys',
            transform_sqrt=True
        )
        X.append(hog_feat)
        y.append(0)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int32)
    return X, y

def train_svm_classifier(X_train, y_train, X_val, y_val, save_model_path='svm_ship_detector.pkl'):
    clf = LinearSVC(max_iter=5000, dual=False, C=4, random_state=42)
    print("开始训练 SVM 分类器 ...")
    clf.fit(X_train, y_train)
    print("训练完成。")

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f"验证集准确率: {acc * 100:.2f}%\n")
    print("分类报告：")
    print(classification_report(y_val, y_pred, target_names=['Non-Ship', 'Ship']))

    dump(clf, save_model_path)
    print(f"SVM 模型已保存到: {save_model_path}")
    return clf

def pyramid(image, scale=1.5, min_size=(64, 64)):
    yield image
    while True:
        w = int(image.shape[1] / scale)
        h = int(image.shape[0] / scale)
        if w < min_size[1] or h < min_size[0]:
            break
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        yield image

def sliding_window(image, step_size, window_size):
    if isinstance(step_size, int):
        step_x, step_y = step_size, step_size
    else:
        step_x, step_y = step_size

    for y in range(0, image.shape[0] - window_size[1] + 1, step_y):
        for x in range(0, image.shape[1] - window_size[0] + 1, step_x):
            yield (x, y, image[y:y + window_size[1], x:x + window_size[0]])

def non_max_suppression(boxes, probs=None, overlap_thresh=0.3):
    if len(boxes) == 0:
        return []
    boxes = boxes.astype("float")
    pick = []
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    x2 = boxes[:,2]
    y2 = boxes[:,3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    if probs is not None:
        idxs = np.argsort(probs)
    else:
        idxs = np.argsort(y2)

    while len(idxs) > 0:
        last = idxs[-1]
        pick.append(last)
        xx1 = np.maximum(x1[last], x1[idxs[:-1]])
        yy1 = np.maximum(y1[last], y1[idxs[:-1]])
        xx2 = np.minimum(x2[last], x2[idxs[:-1]])
        yy2 = np.minimum(y2[last], y2[idxs[:-1]])
        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[last] + areas[idxs[:-1]] - inter)
        suppress = np.where(iou > overlap_thresh)[0]
        idxs = np.delete(idxs, np.concatenate(([len(idxs)-1], suppress)))

    return boxes[pick].astype("int"), (probs[pick] if probs is not None else None)

def detect_ships_in_image(sar_image_path, svm_model_path, window_size=(64,64), 
                          step_size=32, pyramid_scale=1.5, hog_params=None, 
                          detection_thresh=0.0):
    orig = cv2.imread(sar_image_path)
    if orig is None:
        raise FileNotFoundError(f"无法读取图像: {sar_image_path}")
    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    clf = load(svm_model_path)

    if hog_params is None:
        hog_params = {
            'orientations': 9,
            'pixels_per_cell': (8, 8),
            'cells_per_block': (2, 2),
            'block_norm': 'L2-Hys',
            'transform_sqrt': True
        }

    detections = []
    scores = []

    for resized in pyramid(gray, scale=pyramid_scale, min_size=window_size):
        scale_factor = gray.shape[1] / float(resized.shape[1])
        for (x, y, window) in sliding_window(resized, step_size=step_size, window_size=window_size):
            if window.shape[0] != window_size[1] or window.shape[1] != window_size[0]:
                continue
            hog_feat = hog(
                window,
                orientations=hog_params['orientations'],
                pixels_per_cell=hog_params['pixels_per_cell'],
                cells_per_block=hog_params['cells_per_block'],
                block_norm=hog_params['block_norm'],
                transform_sqrt=hog_params['transform_sqrt'],
                visualize=False
            ).reshape(1, -1)

            score = clf.decision_function(hog_feat)[0]
            if score > detection_thresh:
                x1 = int(x * scale_factor)
                y1 = int(y * scale_factor)
                x2 = int((x + window_size[0]) * scale_factor)
                y2 = int((y + window_size[1]) * scale_factor)
                detections.append([x1, y1, x2, y2])
                scores.append(score)

    detections = np.array(detections)
    scores = np.array(scores)

    if len(detections) == 0:
        print("未检测到任何船舶。")
        return np.array([]), np.array([])

    final_boxes, final_scores = non_max_suppression(detections, probs=scores, overlap_thresh=0.3)
    return final_boxes, final_scores

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="HOG+SVM SAR Ship Detection — train and/or detect"
    )
    sub = parser.add_subparsers(dest="mode", required=True)

    # ---- train ----
    train_parser = sub.add_parser("train", help="Train SVM classifier")
    train_parser.add_argument("--ships_dir", required=True,
                              help="Path to directory of positive (ship) image patches")
    train_parser.add_argument("--nons_dir", required=True,
                              help="Path to directory of negative (non-ship) image patches")
    train_parser.add_argument("--model_path", default="svm_ship_detector.pkl",
                              help="Output path for trained SVM model")
    train_parser.add_argument("--patch_size", type=int, nargs=2, default=[64, 64],
                              help="Patch size for HOG extraction (H W)")

    # ---- detect ----
    detect_parser = sub.add_parser("detect", help="Detect ships in a SAR image")
    detect_parser.add_argument("--sar_image", required=True,
                               help="Path to SAR image for detection")
    detect_parser.add_argument("--model_path", default="svm_ship_detector.pkl",
                               help="Path to trained SVM model")
    detect_parser.add_argument("--window_size", type=int, nargs=2, default=[64, 64],
                               help="Sliding window size (H W)")
    detect_parser.add_argument("--step_size", type=int, default=32,
                               help="Sliding window step")
    detect_parser.add_argument("--pyramid_scale", type=float, default=1.5,
                               help="Image pyramid downscale factor")
    detect_parser.add_argument("--detection_thresh", type=float, default=0.0,
                               help="SVM decision function threshold")
    detect_parser.add_argument("--save_result", type=str, default=None,
                               help="Optional path to save detection visualization")

    args = parser.parse_args()

    if args.mode == "train":
        X, y = load_dataset_and_extract_hog(
            args.ships_dir, args.nons_dir, patch_size=tuple(args.patch_size)
        )
        print(f"Loaded {len(y)} samples: ship={int(np.sum(y==1))}, non-ship={int(np.sum(y==0))}")
        print(f"HOG feature dimension: {X.shape[1]}")

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]}, Val: {X_val.shape[0]}")
        train_svm_classifier(X_train, y_train, X_val, y_val, save_model_path=args.model_path)

    elif args.mode == "detect":
        boxes, scores = detect_ships_in_image(
            args.sar_image,
            args.model_path,
            window_size=tuple(args.window_size),
            step_size=args.step_size,
            pyramid_scale=args.pyramid_scale,
            detection_thresh=args.detection_thresh,
        )
        print(f"Detected {len(boxes)} ship(s)")

        img_vis = cv2.imread(args.sar_image)
        if boxes.shape[0] > 0:
            for i, (x1, y1, x2, y2) in enumerate(boxes):
                cv2.rectangle(img_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(img_vis, f"{scores[i]:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        save_path = args.save_result or "detection_result.png"
        cv2.imwrite(save_path, img_vis)
        print(f"Result saved to: {save_path}")
