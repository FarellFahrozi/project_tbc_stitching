
import argparse
import time
from pathlib import Path
import os
import cv2
import torch
import torch.backends.cudnn as cudnn
from numpy import empty, random
import colorama
from colorama import Fore, Back
import math
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent))

# Import local modules
try:
    from .config import WEIGHTS_PATH, CONF_THRESHOLD, IOU_THRESHOLD, IMG_SIZE
    from .postprocessing import PostProcessor
except ImportError:
    from config import WEIGHTS_PATH, CONF_THRESHOLD, IOU_THRESHOLD, IMG_SIZE
    from postprocessing import PostProcessor

# Add yolov7 to path if needed (assuming it's in a sibling directory or installed)
# In a real environment, we'd expect yolov7 to be installed or available in PYTHONPATH
# For this refactor, we assume the user has cloned yolov7 into src/yolov7 or installed it
# Add yolov7 to path - INSERT at 0 to take precedence over src/utils.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "yolov7"))

try:
    from models.experimental import attempt_load
    from utils.datasets import LoadStreams, LoadImages
    from utils.general import check_img_size, check_requirements, check_imshow, non_max_suppression, apply_classifier, \
        scale_coords, xyxy2xywh, strip_optimizer, set_logging, increment_path
    from utils.plots import plot_one_box
    from utils.torch_utils import select_device, load_classifier, time_synchronized, TracedModel
except ImportError as e:
    with open("detect_error.log", "w") as f:
        f.write(f"CRITICAL ERROR: Failed to import YOLOv7 modules.\nException: {e}\n")
        f.write(f"Current Sys Path: {sys.path}\n")
    print(f"CRITICAL ERROR: Failed to import YOLOv7 modules. See detect_error.log for details.")
    sys.exit(1)


def _ultralytics_nms(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False):
    """
    NMS for ultralytics DetectionModel output.

    Ultralytics (YOLOv8/YOLO11) eval-mode output is already decoded:
        [batch, num_preds, 4+nc]  where col 0-3 = x1,y1,x2,y2 in ABSOLUTE
        PIXEL coords of the inference image, col 4..4+nc = class scores.

    YOLOv7's non_max_suppression assumes the first 4 cols are CX,CY,W,H and
    calls xywh2xyxy() internally — feeding xyxy data through it scrambles the
    coordinates into box-sized values that span ~half the image, producing the
    "giant bounding box" symptom visible in the mosaic.

    This function does a correct confidence-filter + torchvision NMS on the
    already-decoded xyxy predictions and returns the same output shape
    ([x1,y1,x2,y2, conf, cls_id] per kept detection) that the rest of
    detect.py expects downstream.
    """
    from torchvision.ops import nms as tv_nms

    output = []
    for pred in prediction:                     # iterate over batch
        # pred: [num_preds, 4+nc]
        nc = pred.shape[1] - 4
        boxes_raw = pred[:, :4]                 # xyxy in inference px space
        scores_raw = pred[:, 4:]                # class scores [num_preds, nc]

        # Max class score and its index per prediction
        conf, cls_idx = scores_raw.max(dim=1)

        # Confidence filter
        mask = conf > conf_thres
        boxes_raw = boxes_raw[mask]
        conf = conf[mask]
        cls_idx = cls_idx[mask].float()

        if classes is not None:
            keep_cls = torch.zeros(len(cls_idx), dtype=torch.bool, device=cls_idx.device)
            for c in classes:
                keep_cls |= (cls_idx == c)
            boxes_raw = boxes_raw[keep_cls]
            conf = conf[keep_cls]
            cls_idx = cls_idx[keep_cls]

        if len(boxes_raw) == 0:
            output.append(torch.zeros((0, 6), device=prediction.device))
            continue

        if agnostic:
            keep = tv_nms(boxes_raw, conf, iou_thres)
        else:
            keep_list = []
            for c in cls_idx.unique():
                idx = (cls_idx == c).nonzero(as_tuple=False).view(-1)
                k = tv_nms(boxes_raw[idx], conf[idx], iou_thres)
                keep_list.append(idx[k])
            keep = torch.cat(keep_list) if keep_list else torch.zeros(0, dtype=torch.long, device=boxes_raw.device)

        det = torch.cat([boxes_raw[keep], conf[keep].unsqueeze(1), cls_idx[keep].unsqueeze(1)], dim=1)
        output.append(det)

    return output


def detect(opt):
    source, weights, view_img, save_txt, imgsz, trace = opt.source, opt.weights, opt.view_img, opt.save_txt, opt.img_size, not opt.no_trace
    save_img = not opt.nosave and not source.endswith('.txt')  # save inference images
    webcam = source.isnumeric() or source.endswith('.txt') or source.lower().startswith(
        ('rtsp://', 'rtmp://', 'http://', 'https://'))

    # Initialize PostProcessor
    post_processor = PostProcessor(output_dir=opt.project)

    # Directories
    save_dir = Path(increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok))  # increment run
    (save_dir / 'labels' if save_txt else save_dir).mkdir(parents=True, exist_ok=True)

    # When reusing an existing project dir (--exist-ok), wipe stale label .txt
    # files from prior runs. detect.py opens label files in 'a' (append) mode,
    # so without this, detections from previous runs silently accumulate and
    # pollute downstream consumers like detect_and_stitch.py (which reads
    # every label file in the directory). This was causing "thousands of AFBs"
    # in the final stitched report even after per-tile detection was fixed.
    if save_txt and opt.exist_ok:
        labels_dir_to_clear = save_dir / 'labels'
        if labels_dir_to_clear.exists():
            stale_count = 0
            for stale in labels_dir_to_clear.glob("*.txt"):
                stale.unlink()
                stale_count += 1
            if stale_count > 0:
                print(Fore.YELLOW +
                      f"[INFO] Cleared {stale_count} stale label file(s) from "
                      f"previous run in {labels_dir_to_clear}" + Fore.RESET)
    
    # Initialize
    set_logging()
    device = select_device(opt.device)
    half = device.type != 'cpu'  # half precision only supported on CUDA

    # Load model
    print(f"Loading weights from: {weights}")
    model = attempt_load(weights, map_location=device)  # load FP32 model

    if model is None:
        print("Failed to load model. Exiting.")
        return

    # Detect ultralytics models (YOLOv8/YOLO11). Their eval-mode output is
    # already decoded xyxy pixel coords, unlike YOLOv7 which outputs raw
    # anchor offsets (cx,cy,w,h). Mixing the two causes the "giant bbox" bug.
    is_ultralytics_model = 'ultralytics' in type(model).__module__
    if is_ultralytics_model:
        print(Fore.CYAN + f"[INFO] Detected ultralytics model ({type(model).__name__}). "
              f"Using xyxy-aware NMS path." + Fore.RESET)
        model = model.float()  # ultralytics FP16 weights need explicit cast for CPU

    stride = int(model.stride.max())  # model stride
    imgsz = check_img_size(imgsz, s=stride)  # check img_size

    if trace:
        model = TracedModel(model, device, opt.img_size)

    if half:
        model.half()  # to FP16

    # Set Dataloader
    vid_path, vid_writer = None, None
    if webcam:
        view_img = check_imshow()
        cudnn.benchmark = True  # set True to speed up constant image size inference
        dataset = LoadStreams(source, img_size=imgsz, stride=stride)
    else:
        dataset = LoadImages(source, img_size=imgsz, stride=stride)

    # Get names and colors
    names = model.module.names if hasattr(model, 'module') else model.names
    colors = [[random.randint(0, 255) for _ in range(3)] for _ in names]

    # Run inference
    if device.type != 'cpu':
        model(torch.zeros(1, 3, imgsz, imgsz).to(device).type_as(next(model.parameters())))  # run once
    old_img_w = old_img_h = imgsz
    old_img_b = 1

    t0 = time.time()
    
    print()
    print(Fore.BLUE + 'DatasetSource:',source)
    print(Fore.BLUE + '---------------------------------------------')
    print('The total number of AFB/FoV :')
    
    count = 0 
    
    for path, img, im0s, vid_cap in dataset:
        count += 1
        img = torch.from_numpy(img).to(device)
        img = img.half() if half else img.float()  # uint8 to fp16/32
        img /= 255.0  # 0 - 255 to 0.0 - 1.0
        if img.ndimension() == 3:
            img = img.unsqueeze(0)

        # Warmup
        if device.type != 'cpu' and (old_img_b != img.shape[0] or old_img_h != img.shape[2] or old_img_w != img.shape[3]):
            old_img_b = img.shape[0]
            old_img_h = img.shape[2]
            old_img_w = img.shape[3]
            for i in range(3):
                model(img, augment=opt.augment)[0]

        # Inference
        t1 = time_synchronized()
        pred = model(img, augment=opt.augment)[0]
        t2 = time_synchronized()

        # Compatibility for models without objectness score (e.g., RT-DETR)
        nc = len(names)

        # One-time diagnostic: dump the raw model output statistics so we can
        # verify (a) the CLI conf_thres reached us, (b) the model output format,
        # and (c) how many anchors are scoring above various thresholds. This
        # makes it possible to distinguish "code bug" from "model bug" when
        # the false-positive count looks unreasonable.
        if not getattr(detect, "_diag_logged", False):
            print(Fore.CYAN + "=" * 60)
            print(Fore.CYAN + "[DIAGNOSTIC] First-tile model output stats")
            print(Fore.CYAN + f"  pred.shape          : {tuple(pred.shape)}")
            print(Fore.CYAN + f"  num_classes (names) : {nc}")
            print(Fore.CYAN + f"  model_type          : {'ultralytics (xyxy-decoded)' if is_ultralytics_model else ('RT-DETR (4+nc)' if pred.shape[2] == 4 + nc else 'YOLOv7 (5+nc)')}")
            print(Fore.CYAN + f"  opt.conf_thres      : {opt.conf_thres}")
            print(Fore.CYAN + f"  opt.iou_thres       : {opt.iou_thres}")
            print(Fore.CYAN + f"  bbox cols range     : [{pred[..., :4].min().item():.3f}, {pred[..., :4].max().item():.3f}]")
            if is_ultralytics_model:
                # col 4..end = class scores (already decoded probabilities)
                conf_scores = pred[..., 4:]
                print(Fore.CYAN + f"  class score range   : [{conf_scores.min().item():.4f}, {conf_scores.max().item():.4f}]")
                for t in (0.1, 0.25, 0.5, 0.7):
                    cnt = (conf_scores > t).sum().item()
                    print(Fore.CYAN + f"  cls score > {t}    : {cnt} preds")
            else:
                raw_scores = pred[..., 4:] if pred.shape[2] == 4 + nc else pred[..., 5:]
                print(Fore.CYAN + f"  raw score range     : [{raw_scores.min().item():.4f}, {raw_scores.max().item():.4f}]")
                for t in (0.1, 0.3, 0.5, 0.7, 0.9):
                    cnt = (raw_scores > t).sum().item()
                    print(Fore.CYAN + f"  raw score > {t}     : {cnt} anchors")
                sig = raw_scores.sigmoid()
                print(Fore.CYAN + f"  sigmoid(raw) range  : [{sig.min().item():.4f}, {sig.max().item():.4f}]")
            print(Fore.CYAN + "=" * 60 + Fore.RESET)
            detect._diag_logged = True

        if pred.shape[2] == 4 + nc:
            # RT-DETR outputs bbox in normalized coordinates (0-1).
            # YOLOv7's NMS and downstream pipeline expect pixel coordinates.
            # Denormalize: multiply by inference image dimensions.
            pred[..., 0] *= img.shape[3]  # cx * width
            pred[..., 1] *= img.shape[2]  # cy * height
            pred[..., 2] *= img.shape[3]  # w  * width
            pred[..., 3] *= img.shape[2]  # h  * height

            cls_scores = pred[..., 4:]

            # Auto-detect score format. Some RT-DETR exports emit RAW LOGITS
            # for class scores (no final sigmoid). YOLOv7 NMS interprets the
            # score column as a probability, so feeding logits in causes the
            # conf-threshold semantics to break and ~hundreds of garbage
            # queries to pass per image (false positives even on negatives).
            # If anything sits outside [0, 1] we treat it as logits and sigmoid.
            if cls_scores.numel() > 0:
                s_min = cls_scores.min().item()
                s_max = cls_scores.max().item()
                if s_min < -1e-3 or s_max > 1.0 + 1e-3:
                    if not getattr(detect, "_logit_warned", False):
                        print(Fore.YELLOW +
                              f"[INFO] RT-DETR class scores look like raw logits "
                              f"(range [{s_min:.3f}, {s_max:.3f}]). "
                              f"Applying sigmoid before NMS." + Fore.RESET)
                        detect._logit_warned = True
                    cls_scores = cls_scores.sigmoid()

            if nc == 1:
                # CRITICAL: YOLOv7's NMS has a single-class shortcut that does
                # `x[:, 5:] = x[:, 4:5]`, OVERWRITING the cls column with the
                # obj column. It assumes single-class YOLO models hardcode
                # cls_conf at 0.5 and put the real confidence in obj_conf.
                # RT-DETR has no obj_conf, so if we set obj=1.0 (the natural
                # choice), NMS clobbers our real class scores with 1.0 and
                # EVERY anchor passes the conf threshold (this was producing
                # ~250 false-positive detections per tile, even on negatives).
                # Fix: put the real class score in BOTH slots so the shortcut
                # copies the correct value.
                pred = torch.cat((pred[..., :4], cls_scores, cls_scores), dim=2)
                if not getattr(detect, "_fix_logged", False):
                    print(Fore.GREEN +
                          f"[FIX-APPLIED] nc==1 RT-DETR conversion: "
                          f"col4 (obj) = real cls_score (max={cls_scores.max().item():.4f}), "
                          f"col5 (cls) = same. NMS conf-threshold will now bite." +
                          Fore.RESET)
                    detect._fix_logged = True
            else:
                # Multi-class: keep obj=1 so the `cls *= obj` step in NMS
                # is a no-op and the final max(cls) filter sees the original
                # probabilities.
                obj_conf = torch.ones_like(pred[..., 4:5])
                pred = torch.cat((pred[..., :4], obj_conf, cls_scores), dim=2)

        # === Per-tile pre-NMS stats: see what the *NMS* sees right before it
        # gets called. This isolates "model gives high scores here" (model bug)
        # from "NMS keeps high-score boxes despite conf filter" (code bug).
        # Compute the same effective score NMS would use: max(cls * obj).
        if pred.shape[2] >= 6:
            obj_col = pred[..., 4]
            cls_cols = pred[..., 5:]
        else:  # YOLOv7 native, untouched
            obj_col = pred[..., 4]
            cls_cols = pred[..., 5:] if pred.shape[2] > 5 else pred[..., 4:5]
        effective = (cls_cols * obj_col.unsqueeze(-1)).max(dim=-1).values
        pre_nms_max = effective.max().item() if effective.numel() > 0 else 0.0
        pre_nms_above = (effective > opt.conf_thres).sum().item()

        # Apply NMS.
        # For ultralytics models the first 4 cols are already x1,y1,x2,y2 in
        # inference pixel space — use the xyxy-aware NMS that does NOT call
        # xywh2xyxy internally. For YOLOv7/RT-DETR use the existing path.
        if is_ultralytics_model:
            pred = _ultralytics_nms(pred, opt.conf_thres, opt.iou_thres,
                                    classes=opt.classes, agnostic=opt.agnostic_nms)
        else:
            pred = non_max_suppression(pred, opt.conf_thres, opt.iou_thres, classes=opt.classes, agnostic=opt.agnostic_nms)
        t3 = time_synchronized()

        # Drop invalid (NaN/Inf) detections. RT-DETR can occasionally emit
        # non-finite coords that survive NMS and then crash int() conversion
        # downstream (save_crop) or contaminate the label .txt files that the
        # stitching pipeline reads back.
        for i in range(len(pred)):
            if pred[i] is not None and len(pred[i]):
                valid = torch.isfinite(pred[i][:, :4]).all(dim=1)
                if not valid.all():
                    pred[i] = pred[i][valid]

        nms_out_count = sum(len(p) if p is not None else 0 for p in pred)
        print(Fore.MAGENTA +
              f"  [tile {count}] effective_max={pre_nms_max:.4f}  "
              f"above_conf({opt.conf_thres})={pre_nms_above}  "
              f"nms_kept={nms_out_count}" + Fore.RESET)

        # Process detections
        for i, det in enumerate(pred):  # detections per image
            if webcam:  # batch_size >= 1
                p, s, im0, frame = path[i], '%g: ' % i, im0s[i].copy(), dataset.count
            else:
                p, s, im0, frame = path, '', im0s, getattr(dataset, 'frame', 0)

            p = Path(p)  # to Path
            save_path = str(save_dir / p.name)  # img.jpg
            txt_path = str(save_dir / 'labels' / p.stem) + ('' if dataset.mode == 'image' else f'_{frame}')  # img.txt
            gn = torch.tensor(im0.shape)[[1, 0, 1, 0]]  # normalization gain whwh
            
            # Use PostProcessor to handle logic
            post_processor.process_detections(str(p), det, im0.shape)

            if len(det):
                # Rescale boxes from img_size to im0 size
                det[:, :4] = scale_coords(img.shape[2:], det[:, :4], im0.shape).round()

                # Print results
                for c in det[:, -1].unique():
                    n = (det[:, -1] == c).sum()  # detections per class
                    s += f"{n} {names[int(c)]}{'s' * (n > 1)}, "  # add to string

                # Write results
                for *xyxy, conf, cls in reversed(det):
                    # Save cropped object
                    post_processor.save_crop(im0, xyxy, int(cls))
                    
                    if save_txt:  # Write to file
                        xywh = (xyxy2xywh(torch.tensor(xyxy).view(1, 4)) / gn).view(-1).tolist()  # normalized xywh
                        line = (cls, *xywh, conf) if opt.save_conf else (cls, *xywh)  # label format
                        with open(txt_path + '.txt', 'a') as f:
                            f.write(('%g ' * len(line)).rstrip() % line + '\n')

                    if save_img or view_img:  # Add bbox to image
                        label = f'{names[int(cls)]} {conf:.2f}'
                        plot_one_box(xyxy, im0, label=label, color=colors[int(cls)], line_thickness=1)
            
            # Print time (inference + NMS)
            # print(f'{s}Done. ({(1E3 * (t2 - t1)):.1f}ms) Inference, ({(1E3 * (t3 - t2)):.1f}ms) NMS')
            
            print(f"{count} {os.path.basename(path)}   : {s}")

            # Stream results
            if view_img:
                cv2.imshow(str(p), im0)
                cv2.waitKey(1)  # 1 millisecond

            # Save results (image with detections)
            if save_img:
                if dataset.mode == 'image':
                    cv2.imwrite(save_path, im0)
                else:  # 'video' or 'stream'
                    if vid_path != save_path:  # new video
                        vid_path = save_path
                        if isinstance(vid_writer, cv2.VideoWriter):
                            vid_writer.release()  # release previous video writer
                        if vid_cap:  # video
                            fps = vid_cap.get(cv2.CAP_PROP_FPS)
                            w = int(vid_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                            h = int(vid_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        else:  # stream
                            fps, w, h = 30, im0.shape[1], im0.shape[0]
                            save_path += '.mp4'
                        vid_writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                    vid_writer.write(im0)

    if save_txt or save_img:
        s = f"\n{len(list(save_dir.glob('labels/*.txt')))} labels saved to {save_dir / 'labels'}" if save_txt else ''
        # print(f"Results saved to {save_dir}{s}")
    
    print(f'\nAll results are saved in: {save_dir}') 
    print(f'Time Process: {time.time() - t0:.3f}s')
    
    # Generate final report using PostProcessor
    post_processor.generate_report(len(dataset))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default=str(WEIGHTS_PATH), help='model.pt path(s)')
    parser.add_argument('--source', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--img-size', type=int, default=IMG_SIZE, help='inference size (pixels)')
    parser.add_argument('--conf-thres', type=float, default=CONF_THRESHOLD, help='object confidence threshold')
    parser.add_argument('--iou-thres', type=float, default=IOU_THRESHOLD, help='IOU threshold for NMS')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--view-img', action='store_true', help='display results')
    parser.add_argument('--save-txt', action='store_true', help='save results to *.txt')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in --save-txt labels')
    parser.add_argument('--nosave', action='store_true', help='do not save images/videos')
    parser.add_argument('--classes', nargs='+', type=int, help='filter by class: --class 0, or --class 0 2 3')
    parser.add_argument('--agnostic-nms', action='store_true', help='class-agnostic NMS')
    parser.add_argument('--augment', action='store_true', help='augmented inference')
    parser.add_argument('--update', action='store_true', help='update all models')
    parser.add_argument('--project', default='runs/detect', help='save results to project/name')
    parser.add_argument('--name', default='exp', help='save results to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--no-trace', action='store_true', help='don`t trace model')
    opt = parser.parse_args()
    print(opt)
    
    try:
        with torch.no_grad():
            if opt.update:  # update all models (to fix SourceChangeWarning)
                for opt.weights in [str(WEIGHTS_PATH)]:
                    detect(opt)
                    strip_optimizer(opt.weights)
            else:
                detect(opt)
    except Exception as e:
        import traceback
        with open("runtime_error.log", "w") as f:
            f.write(f"CRITICAL RUNTIME ERROR:\n")
            f.write(traceback.format_exc())
        print(f"CRITICAL RUNTIME ERROR: See runtime_error.log for details.")
        sys.exit(1)