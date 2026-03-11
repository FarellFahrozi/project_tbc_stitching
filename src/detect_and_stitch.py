import argparse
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
    parser.add_argument("--weights", default="models/best.pt", help="Path to YOLOv7 weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    
    # Stitching params
    parser.add_argument("--rows", type=int, default=None, help="Grid rows")
    parser.add_argument("--cols", type=int, default=None, help="Grid cols")
    parser.add_argument("--overlap", type=float, default=0.3, help="Overlap ratio")
    parser.add_argument("--mode", choices=["grid", "feature"], default="grid", help="Stitching mode")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU in stitching")
    parser.add_argument("--max-dim", type=int, default=None, help="Resize tiles so max dimension <= this value (for speed & uniformity)")
    
    return parser.parse_args()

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
        
        cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (255, 0, 255), 2)
        cv2.putText(image, "AFB", (x_min, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

def main():
    args = parse_args()
    setup_logging(level=logging.INFO)
    logger = logging.getLogger("DetectStitch")
    
    input_path = Path(args.input)
    base_output_dir = Path(args.output)
    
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
    output_dir = base_output_dir / f"overlap{overlap_percent}" / input_path.name
    output_dir.mkdir(parents=True, exist_ok=True)
    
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
    
    mosaic_h, mosaic_w = mosaic.shape[:2]  # typically tile_h, tile_w due to scaling in pipeline
    scale_x = mosaic_w / canvas_w
    scale_y = mosaic_h / canvas_h
    
    all_boxes_mosaic = []
    
    post_processor = PostProcessor()
    
    tile_detection_summaries = []
    
    for idx, file_path in enumerate(files):
        label_file = labels_dir / f"{file_path.stem}.txt"
        
        has_detection = False
        num_detections = 0
        
        if label_file.exists():
            with open(label_file, "r") as f:
                lines = f.readlines()
            
            H = transforms[idx]
            if H is not None:
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 5: continue
                    
                    has_detection = True
                    num_detections += 1
                    
                    cls_id = int(parts[0])
                    cx = float(parts[1]) * tile_w
                    cy = float(parts[2]) * tile_h
                    bw = float(parts[3]) * tile_w
                    bh = float(parts[4]) * tile_h
                    
                    # Original corners in raw tile
                    x_min = cx - bw / 2
                    y_min = cy - bh / 2
                    x_max = cx + bw / 2
                    y_max = cy + bh / 2
                    
                    pts = np.array([[[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]]], dtype=np.float32)
                    warped = cv2.perspectiveTransform(pts, H)[0]
                    
                    w_xmin = np.min(warped[:, 0])
                    w_ymin = np.min(warped[:, 1])
                    w_xmax = np.max(warped[:, 0])
                    w_ymax = np.max(warped[:, 1])
                    
                    # Scale to final mosaic size
                    w_xmin *= scale_x
                    w_xmax *= scale_x
                    w_ymin *= scale_y
                    w_ymax *= scale_y
                    
                    # Clamp
                    w_xmin = max(0, w_xmin)
                    w_ymin = max(0, w_ymin)
                    w_xmax = min(mosaic_w, w_xmax)
                    w_ymax = min(mosaic_h, w_ymax)
                    
                    # Convert to YOLO format for mosaic
                    new_cx = (w_xmin + w_xmax) / 2 / mosaic_w
                    new_cy = (w_ymin + w_ymax) / 2 / mosaic_h
                    new_bw = (w_xmax - w_xmin) / mosaic_w
                    new_bh = (w_ymax - w_ymin) / mosaic_h
                    
                    # Keep conf if available
                    if len(parts) >= 6:
                        conf = float(parts[5])
                        all_boxes_mosaic.append([cls_id, new_cx, new_cy, new_bw, new_bh, conf])
                    else:
                        all_boxes_mosaic.append([cls_id, new_cx, new_cy, new_bw, new_bh])
        
        # Accumulate metrics
        if has_detection:
            post_processor.positive_fovs += 1
            # We don't accumulate total_afb here anymore, since we will count unique boxes after NMS
            
        if num_detections > 0:
            tile_detection_summaries.append(f"{idx+1} {file_path.name:15} : {num_detections} AFB{'s' if num_detections > 1 else ''},")
        else:
            tile_detection_summaries.append(f"{idx+1} {file_path.name:15} :")
            
    # Apply Non-Maximum Suppression (NMS) to eliminate duplicate overlapping boxes
    logger.info("Applying NMS on projected bounding boxes...")
    if len(all_boxes_mosaic) > 0:
        bboxes = []
        scores = []
        for box in all_boxes_mosaic:
            # box: cls_id, new_cx, new_cy, new_bw, new_bh, [conf]
            cx = box[1] * mosaic_w
            cy = box[2] * mosaic_h
            bw = box[3] * mosaic_w
            bh = box[4] * mosaic_h
            
            x_min = int(cx - bw / 2)
            y_min = int(cy - bh / 2)
            bboxes.append([x_min, y_min, int(bw), int(bh)])
            
            if len(box) >= 6:
                scores.append(float(box[5]))
            else:
                scores.append(1.0)
                
        iou_threshold = 0.45
        score_threshold = 0.0
        indices = cv2.dnn.NMSBoxes(bboxes, scores, score_threshold, iou_threshold)
        
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            all_boxes_mosaic = [all_boxes_mosaic[i] for i in indices]
        else:
            all_boxes_mosaic = []
            
    post_processor.total_afb = len(all_boxes_mosaic)

    # Save transformed labels
    out_mosaic_path = output_dir / f"{input_path.name}_mosaic_detect.jpg"
    out_label_path = output_dir / f"{input_path.name}_mosaic_detect.txt"
    
    with open(out_label_path, "w") as f:
        for box in all_boxes_mosaic:
            f.write(" ".join(map(str, box)) + "\n")
            
    # Draw boxes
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
