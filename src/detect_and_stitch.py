import argparse
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np

# Adjust the import path if necessary
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline import StitchingPipeline
from src.tbc_detection.main_pipeline import run_pipeline
from src.tbc_detection.postprocessing import PostProcessor
from src.utils import save_image, setup_logging
import logging

def parse_args():
    parser = argparse.ArgumentParser(
        description="Detect then Stitch workflow for highly accurate TBC detection."
    )
    parser.add_argument("--input", "-i", required=True, help="Input folder of raw tiles")
    parser.add_argument("--output", "-o", default="runs/detect_stitch", help="Output directory")
    parser.add_argument("--weights", default="models/best_rtdetr.pt", help="Path to YOLOv7 weights") #change the models
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    
    # Stitching params
    parser.add_argument("--rows", type=int, default=None, help="Grid rows")
    parser.add_argument("--cols", type=int, default=None, help="Grid cols")
    parser.add_argument("--overlap", type=float, default=0.3, help="Overlap ratio")
    parser.add_argument("--mode", choices=["grid", "feature"], default="grid", help="Stitching mode")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU in stitching")
    parser.add_argument("--max-dim", type=int, default=None, help="Resize tiles so max dimension <= this value (for speed & uniformity)")
    
    return parser.parse_args()

def _custom_nms(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list:
    """
    Standard greedy Non-Maximum Suppression in xyxy format.
    Replaces cv2.dnn.NMSBoxes which has known reliability issues with large inputs
    and mixed Python int/float types (was silently collapsing thousands of boxes
    down to 1 in this pipeline).
    Returns indices of kept boxes (highest score first).

    Kept available as a fallback; the main pipeline now uses
    `_weighted_box_fusion` which preserves contributor information needed
    for owner-tile attribution.
    """
    n = len(boxes_xyxy)
    if n == 0:
        return []

    x1 = boxes_xyxy[:, 0].astype(np.float32)
    y1 = boxes_xyxy[:, 1].astype(np.float32)
    x2 = boxes_xyxy[:, 2].astype(np.float32)
    y2 = boxes_xyxy[:, 3].astype(np.float32)

    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / union, 0.0)

        order = rest[iou <= iou_threshold]

    return keep


def _weighted_box_fusion(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    src_tile_idx: np.ndarray,
    iou_threshold: float = 0.3,
):
    """
    Weighted Box Fusion (Solovyev et al., 2021) for de-duplicating detections
    from overlapping tile regions.

    Greedy NMS discards all-but-one in a duplicate cluster, which means
    sub-pixel homography drift between adjacent tiles produces a noisy bbox
    position. WBF instead averages cluster members weighted by score,
    yielding a more accurate fused box.

    Args:
        boxes_xyxy: (N, 4) float in mosaic pixel coords.
        scores:     (N,) float confidence.
        src_tile_idx: (N,) int — which source tile produced each box.
        iou_threshold: minimum IoU to merge into an existing cluster.

    Returns:
        fused_boxes  (M, 4)
        fused_scores (M,)
        primary_src  (M,)  — tile idx of highest-conf contributor (owner).
        cluster_size (M,)  — number of source boxes fused.
    """
    n = len(boxes_xyxy)
    if n == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )

    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    src_tile_idx = np.asarray(src_tile_idx, dtype=np.int64)

    order = np.argsort(-scores)
    clusters: list[list[int]] = []
    fused_boxes: list[np.ndarray] = []

    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
        x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
        iw = max(0.0, x2 - x1); ih = max(0.0, y2 - y1)
        inter = iw * ih
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return float(inter / union) if union > 0 else 0.0

    for src in order:
        box = boxes_xyxy[src]
        best_iou = 0.0
        best_cluster = -1
        for ci, fbox in enumerate(fused_boxes):
            iou = _iou(box, fbox)
            if iou > best_iou:
                best_iou = iou
                best_cluster = ci

        if best_cluster >= 0 and best_iou >= iou_threshold:
            clusters[best_cluster].append(int(src))
            members = clusters[best_cluster]
            w = scores[members]
            wsum = float(w.sum())
            if wsum > 0:
                fused_boxes[best_cluster] = (
                    boxes_xyxy[members] * w[:, None]
                ).sum(axis=0) / wsum
            else:
                fused_boxes[best_cluster] = boxes_xyxy[members].mean(axis=0)
        else:
            clusters.append([int(src)])
            fused_boxes.append(box.copy())

    M = len(clusters)
    out_boxes = np.stack(fused_boxes, axis=0).astype(np.float32) if M > 0 \
        else np.zeros((0, 4), dtype=np.float32)
    out_scores = np.zeros(M, dtype=np.float32)
    out_primary = np.zeros(M, dtype=np.int64)
    out_size = np.zeros(M, dtype=np.int64)
    for ci, members in enumerate(clusters):
        s = scores[members]
        out_scores[ci] = float(s.mean())
        best_member = members[int(np.argmax(s))]
        out_primary[ci] = int(src_tile_idx[best_member])
        out_size[ci] = len(members)

    return out_boxes, out_scores, out_primary, out_size


def draw_yolo_boxes(image, boxes_yolo, img_w, img_h):
    """Draw YOLO format boxes (cls, cx, cy, w, h) onto image."""
    for box in boxes_yolo:
        # box could be 5 or 6 elements depending on if conf is present
        cls_id = int(box[0])
        cx = box[1] * img_w
        cy = box[2] * img_h
        bw = box[3] * img_w
        bh = box[4] * img_h
        
        # Calculate min max
        x_min = int(cx - bw / 2)
        y_min = int(cy - bh / 2)
        x_max = int(cx + bw / 2)
        y_max = int(cy + bh / 2)
        
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
        cv2.putText(image, "AFB", (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

def main():
    args = parse_args()
    setup_logging(level=logging.INFO)
    logger = logging.getLogger("DetectStitch")
    
    input_path = Path(args.input)
    base_output_dir = Path(args.output)

    # Validate input folder exists before doing anything else.
    if not input_path.exists() or not input_path.is_dir():
        # Try to find the sample name in sibling category folders so the user
        # gets an actionable hint instead of a cryptic subprocess crash.
        sample_name = input_path.name
        parent_category = input_path.parent  # e.g. datasets/tb3+
        datasets_root = parent_category.parent  # e.g. datasets/
        hints = []
        if datasets_root.is_dir():
            for cat_dir in sorted(datasets_root.iterdir()):
                if cat_dir.is_dir() and (cat_dir / sample_name).is_dir():
                    hints.append(str(cat_dir / sample_name))
        hint_msg = ""
        if hints:
            hint_msg = f"\n  Did you mean one of these?\n" + "\n".join(f"    {h}" for h in hints)
        logger.error(
            f"Input folder does not exist: {input_path.resolve()}{hint_msg}"
        )
        sys.exit(1)

    # Determine the current overlap ratio early to create the proper folder structure
    current_overlap = args.overlap
    overlap_file = input_path / "overlap.txt"
    if overlap_file.exists():
        try:
            with open(overlap_file, "r") as f:
                val = float(f.read().strip())
                if 0.0 <= val <= 1.0:
                    current_overlap = val
        except Exception:
            pass
            
    overlap_percent = int(current_overlap * 100)
    # Resolve to absolute path before creating. pathlib.Path.mkdir(parents=True)
    # can fail with WinError 2 on Windows for nested relative paths when the cwd
    # resolution recursion stalls. os.makedirs on an absolute path is the
    # battle-tested fallback that handles these edge cases.
    output_dir = (base_output_dir / f"overlap{overlap_percent}" / input_path.name).absolute()
    os.makedirs(output_dir, exist_ok=True)
    
    logger.info(f"=== Starting Detect-then-Stitch Workflow ===")
    logger.info(f"Input: {input_path}")
    logger.info(f"Target Output: {output_dir}")
    
    # Step 1: Detect on raw tiles
    logger.info("--- Step 1: Running Detection on Raw Tiles ---")
    tmp_proj = str(output_dir)
    tmp_name = "detected_tiles"
    
    labels_dir = run_pipeline(
        source=str(input_path),
        weights=args.weights,
        conf=args.conf,
        project=tmp_proj,
        name=tmp_name,
        exist_ok=True
    )
    
    if labels_dir is None:
        # Fallback if the return failed
        labels_dir = Path(tmp_proj) / tmp_name
    
    labels_dir = Path(labels_dir) / "labels"
    logger.info(f"Detection completed. Labels saved at {labels_dir}")
    
    # Step 2: Stitch tiles
    logger.info("--- Step 2: Running Stitching Pipeline ---")
    pipeline = StitchingPipeline(
        use_deep_learning=not args.no_gpu,
        blend_mode="multiband",
        overlap_ratio=args.overlap,
        mode=args.mode
    )
    
    mosaic, metadata = pipeline.stitch_folder(
        input_path,
        n_rows=args.rows,
        n_cols=args.cols,
        max_dim=args.max_dim,
        return_metadata=True
    )
    
    # Step 3: Project Bounding Boxes
    logger.info("--- Step 3: Projecting Bounding Boxes ---")
    files = metadata["files"]
    transforms = metadata["transforms"]
    tile_h, tile_w = metadata["tile_shape"]
    canvas_w, canvas_h = metadata["canvas_size"]
    cmin, rmin = metadata.get("crop_offset", (0, 0))
    raw_mosaic = metadata.get("raw_mosaic")  # un-enhanced mosaic (#4)

    mosaic_h, mosaic_w = mosaic.shape[:2]

    # Collect projected boxes in xyxy + parallel arrays for fusion.
    # We track src_tile_idx so post-fusion we can rebuild per-tile counts
    # that sum exactly to the unique mosaic count (#1 owner-tile tracking).
    projected_xyxy: list[list[float]] = []
    projected_scores: list[float] = []
    projected_cls: list[int] = []
    projected_src_tile: list[int] = []

    raw_per_tile_count: list[int] = [0] * len(files)  # raw (pre-fusion) per-tile count

    post_processor = PostProcessor()

    for idx, file_path in enumerate(files):
        label_file = labels_dir / f"{file_path.stem}.txt"

        if not label_file.exists():
            continue

        H = transforms[idx]
        if H is None:
            continue

        with open(label_file, "r") as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            cls_id = int(parts[0])
            cx = float(parts[1]) * tile_w
            cy = float(parts[2]) * tile_h
            bw = float(parts[3]) * tile_w
            bh = float(parts[4]) * tile_h

            x_min = cx - bw / 2
            y_min = cy - bh / 2
            x_max = cx + bw / 2
            y_max = cy + bh / 2

            pts = np.array(
                [[[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]],
                dtype=np.float32,
            )
            warped = cv2.perspectiveTransform(pts, H)[0]

            w_xmin = float(np.min(warped[:, 0]) - cmin)
            w_ymin = float(np.min(warped[:, 1]) - rmin)
            w_xmax = float(np.max(warped[:, 0]) - cmin)
            w_ymax = float(np.max(warped[:, 1]) - rmin)

            # Centroid-based filter (#2): drop boxes whose centroid falls
            # outside the cropped mosaic canvas. This avoids the aggressive
            # clamp-to-edge that was producing degenerate bboxes near tile
            # corners after auto_crop_black.
            center_x = (w_xmin + w_xmax) * 0.5
            center_y = (w_ymin + w_ymax) * 0.5
            if not (0.0 <= center_x < mosaic_w and 0.0 <= center_y < mosaic_h):
                continue

            # Clamp to canvas only for storage (display safety); centroid
            # already inside canvas, so clamp loss is at most a half-bbox.
            x1 = max(0.0, w_xmin)
            y1 = max(0.0, w_ymin)
            x2 = min(float(mosaic_w), w_xmax)
            y2 = min(float(mosaic_h), w_ymax)

            if (x2 - x1) < 1.0 or (y2 - y1) < 1.0:
                continue  # degenerate after clamp

            conf = float(parts[5]) if len(parts) >= 6 else 1.0

            projected_xyxy.append([x1, y1, x2, y2])
            projected_scores.append(conf)
            projected_cls.append(cls_id)
            projected_src_tile.append(idx)
            raw_per_tile_count[idx] += 1

    total_projected = len(projected_xyxy)
    logger.info(f"Applying Weighted Box Fusion on {total_projected} projected boxes...")

    # Weighted Box Fusion (#3) — gentler than greedy NMS for sub-pixel
    # drift between adjacent tiles, and returns the primary contributor
    # tile per fused box (used for owner-tile attribution).
    if total_projected > 0:
        boxes_arr = np.array(projected_xyxy, dtype=np.float32)
        scores_arr = np.array(projected_scores, dtype=np.float32)
        src_arr = np.array(projected_src_tile, dtype=np.int64)
        cls_arr = np.array(projected_cls, dtype=np.int64)

        fused_boxes, fused_scores, fused_owner, fused_size = _weighted_box_fusion(
            boxes_arr, scores_arr, src_arr, iou_threshold=0.3
        )

        logger.info(
            f"WBF: {total_projected} projected -> {len(fused_boxes)} unique "
            f"(merged {total_projected - len(fused_boxes)} duplicates)"
        )

        # Rebuild all_boxes_mosaic from fused output (yolo-normalized + conf).
        # Class id is taken from the highest-conf contributor per cluster.
        all_boxes_mosaic = []
        owner_per_tile_count = [0] * len(files)
        for i in range(len(fused_boxes)):
            x1, y1, x2, y2 = fused_boxes[i]
            new_cx = (x1 + x2) * 0.5 / mosaic_w
            new_cy = (y1 + y2) * 0.5 / mosaic_h
            new_bw = (x2 - x1) / mosaic_w
            new_bh = (y2 - y1) / mosaic_h
            owner = int(fused_owner[i])
            # Determine cls of primary contributor
            primary_mask = (src_arr == owner)
            if primary_mask.any():
                cls_in_owner = cls_arr[primary_mask]
                scores_in_owner = scores_arr[primary_mask]
                cls_id = int(cls_in_owner[int(np.argmax(scores_in_owner))])
            else:
                cls_id = int(cls_arr[0]) if len(cls_arr) > 0 else 0
            all_boxes_mosaic.append(
                [cls_id, float(new_cx), float(new_cy), float(new_bw), float(new_bh), float(fused_scores[i])]
            )
            owner_per_tile_count[owner] += 1
    else:
        all_boxes_mosaic = []
        owner_per_tile_count = [0] * len(files)

    # Per-tile detection summaries (#1): show BOTH raw detection count
    # (pre-fusion) and post-fusion owner-tile count. The owner column sums
    # exactly to total_afb on the mosaic.
    tile_detection_summaries = []
    for idx, file_path in enumerate(files):
        raw_n = raw_per_tile_count[idx]
        own_n = owner_per_tile_count[idx]
        if raw_n > 0 or own_n > 0:
            tile_detection_summaries.append(
                f"{idx+1} {file_path.name:15} : raw={raw_n}, owned={own_n} AFB,"
            )
        else:
            tile_detection_summaries.append(f"{idx+1} {file_path.name:15} :")

    post_processor.total_afb = len(all_boxes_mosaic)
    post_processor.positive_fovs = sum(1 for n in owner_per_tile_count if n > 0)

    # Save transformed labels
    out_mosaic_path = output_dir / f"{input_path.name}_mosaic_detect.jpg"
    out_label_path = output_dir / f"{input_path.name}_mosaic_detect.txt"

    with open(out_label_path, "w") as f:
        for box in all_boxes_mosaic:
            f.write(" ".join(map(str, box)) + "\n")

    # Save un-enhanced mosaic (#4). raw_mosaic has identical geometry to the
    # enhanced `mosaic` (same crop offsets, same canvas size) — only the
    # CLAHE/saturation/sharpen pixel transforms differ. Crops taken at any
    # bbox in raw_mosaic are visually consistent with the (preprocessed)
    # source tiles that the detector saw.
    if raw_mosaic is not None:
        out_raw_path = output_dir / f"{input_path.name}_mosaic_raw.jpg"
        save_image(raw_mosaic.copy(), out_raw_path)
        logger.info(f"Saved raw (un-enhanced) mosaic to: {out_raw_path}")

        out_raw_detect_path = output_dir / f"{input_path.name}_mosaic_raw_detect.jpg"
        raw_annotated = raw_mosaic.copy()
        draw_yolo_boxes(raw_annotated, all_boxes_mosaic, mosaic_w, mosaic_h)
        save_image(raw_annotated, out_raw_detect_path)
        logger.info(f"Saved annotated raw mosaic to: {out_raw_detect_path}")

    # Draw boxes on the enhanced mosaic for human viewing.
    draw_yolo_boxes(mosaic, all_boxes_mosaic, mosaic_w, mosaic_h)
    save_image(mosaic, out_mosaic_path)

    logger.info(f"Saved annotated mosaic to: {out_mosaic_path}")
    logger.info(f"Saved mosaic labels to: {out_label_path}")
    
    # Generate final report
    report_str = post_processor.generate_report(len(files))
    
    # Also save the report output into a text file in the output folder
    out_report_path = output_dir / f"{input_path.name}_classification_report.txt"
    try:
        with open(out_report_path, "w") as rf:
            # We add styling headers similarly to terminal output for clarity
            rf.write("=============================================\n")
            rf.write("               RESULT MOSAIC                 \n")
            rf.write("=============================================\n")
            
            # PostProcessor may return None or strings depending on implementation, 
            # so we'll just write whatever we have from post_processor itself if logic is inside
            
            # Reconstruct the metrics since generate_report() might just print
            total_fovs = len(files)
            total_afb = post_processor.total_afb
            fovs_pos = post_processor.positive_fovs
            fovs_neg = total_fovs - fovs_pos
            avg_afb = total_afb / fovs_pos if fovs_pos > 0 else 0
            
            result_class = "Negatif"
            if fovs_pos == 0:
                result_class = "Negatif"
            elif 1 <= total_afb <= 9 and fovs_pos <= 100:
                result_class = f"Scanty ({total_afb} AFB/100 FoV)"
            elif 10 <= total_afb <= 99 and fovs_pos <= 100:
                result_class = "TB 1+"
            elif 1 <= avg_afb <= 10:
                result_class = "TB 2+"
            elif avg_afb > 10:
                result_class = "TB 3+"
                
            rf.write(f"Total Field of View          : {total_fovs} images\n")
            rf.write(f"Total Boxes                  : {total_afb} AFB\n")
            rf.write(f"Total FoVs(+)                : {fovs_pos} FoVs\n")
            rf.write(f"Total FoVs(-)                : {fovs_neg} FoVs\n")
            rf.write(f"Av AFB/FoVs(+)               : {int(avg_afb)} AFB/FoVs(+)\n")
            rf.write(f"Classification Result        : {result_class}\n")
            rf.write("---------------------------------------------\n\n")
            rf.write("The total number of AFB/FoV :\n")
            for summary_line in tile_detection_summaries:
                rf.write(summary_line + "\n")
            
        logger.info(f"Saved classification report to: {out_report_path}")
    except Exception as e:
        logger.error(f"Failed to write classification report: {e}")

    out_csv_path = output_dir / f"{input_path.name}_classification_report.csv"
    try:
        import csv
        with open(out_csv_path, "w", newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "Total Field of view",
                "total boxes",
                "total FoVs(+)",
                "total FoVs(-)",
                "Av AFB/FoVs(+)",
                "Classification Result"
            ])
            writer.writerow([
                total_fovs,
                total_afb,
                fovs_pos,
                fovs_neg,
                int(avg_afb),
                result_class
            ])
        logger.info(f"Saved classification report CSV to: {out_csv_path}")
    except Exception as e:
        logger.error(f"Failed to write classification report CSV: {e}")

if __name__ == "__main__":
    main()
