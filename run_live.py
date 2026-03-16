#!/usr/bin/env python3
"""Live stereo depth + conveyor belt cross-section measurement.

Workflow:
  1. First frame: click points to draw polyline across belt, ENTER to confirm
  2. SPACE to capture baseline (empty belt)
  3. Live: shows depth profile, cross-sectional area (cm²), centroid (cm)
"""

import os, sys, argparse, logging, yaml
import numpy as np
import cv2
import torch
import torch._dynamo
torch._dynamo.config.disable = True

code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, code_dir)

from omegaconf import OmegaConf
from core.utils.utils import InputPadder
from Utils import AMP_DTYPE, set_logging_format, set_seed, vis_disparity

# OV4689: 2688x1520 native, 2µm pixel pitch → f_px_full = 3mm/0.002mm = 1500
# At 640x480 capture (binned ~4.2x horizontally): f_px ≈ 357
FOCAL_PX_AT_640 = 357.0


def parse_args():
    p = argparse.ArgumentParser(description="Stereo conveyor belt measurement")
    p.add_argument("--model_dir", default=f"{code_dir}/weights/23-36-37/model_best_bp2_serialize.pth")
    p.add_argument("--dev", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--swap_lr", action="store_true")
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--valid_iters", type=int, default=4)
    p.add_argument("--max_disp", type=int, default=192)
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--focal_px", type=float, default=None,
                   help="focal length in px at capture res (default: estimated from OV4689)")
    p.add_argument("--baseline_m", type=float, default=0.06, help="stereo baseline in meters")
    return p.parse_args()


# ── Stereo geometry ───────────────────────────────────────────────────────────

def disp_to_depth(disp, f_px, baseline_m):
    """Convert disparity map to depth in meters. Avoids div-by-zero."""
    safe_disp = np.maximum(disp, 0.5)
    return f_px * baseline_m / safe_disp


def sample_polyline(points, depth_map):
    """Sample depth along polyline. Returns (cum_dist_px, depth_values)."""
    if len(points) < 2:
        return np.array([]), np.array([])
    coords = []
    for i in range(len(points) - 1):
        x0, y0 = points[i]
        x1, y1 = points[i + 1]
        n = max(int(np.hypot(x1 - x0, y1 - y0)), 1)
        xs = np.linspace(x0, x1, n, dtype=np.float64)
        ys = np.linspace(y0, y1, n, dtype=np.float64)
        coords.append(np.stack([xs, ys], axis=1))
    coords = np.concatenate(coords, axis=0)
    H, W = depth_map.shape
    xi = np.clip(np.round(coords[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(coords[:, 1]).astype(int), 0, H - 1)
    vals = depth_map[yi, xi]
    diffs = np.diff(coords, axis=0)
    cum_dist = np.concatenate([[0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    return cum_dist, vals


def compute_cross_section(cum_dist_px, baseline_depth, current_depth, f_px, mean_depth_m):
    """Compute cross-sectional area (cm²) and centroid (cm) of material above belt.

    Height = baseline_depth - current_depth (material is closer → smaller depth).
    Width per pixel = mean_depth / f_px (metric size of a pixel at belt distance).
    """
    height_m = np.maximum(baseline_depth - current_depth, 0)  # meters
    m_per_px = mean_depth_m / f_px  # lateral scale at belt distance
    # Convert pixel distances to meters
    cum_dist_m = cum_dist_px * m_per_px
    # Cross-sectional area: integrate height over width
    area_m2 = np.trapezoid(height_m, cum_dist_m)
    area_cm2 = area_m2 * 1e4

    # Centroid (weighted by height)
    total = np.sum(height_m)
    if total > 1e-9:
        cx_m = np.sum(cum_dist_m * height_m) / total  # along-line position
        cy_m = np.sum(height_m * height_m) / (2 * total)  # mean height / 2
    else:
        cx_m = cy_m = 0.0
    cx_cm = cx_m * 100
    cy_cm = cy_m * 100
    return area_cm2, cx_cm, cy_cm


# ── Visualization ─────────────────────────────────────────────────────────────

def draw_profile_plot(cum_dist_m, baseline_depth, current_depth, area_cm2, cx_cm, cy_cm,
                      plot_h=200, plot_w=400):
    """Depth profile plot with real units."""
    plot = np.zeros((plot_h, plot_w, 3), dtype=np.uint8)
    if len(cum_dist_m) < 2:
        return plot

    height_m = np.maximum(baseline_depth - current_depth, 0)
    height_cm = height_m * 100

    margin = 25
    pw = plot_w - 2 * margin
    ph = plot_h - 2 * margin

    hmax = max(height_cm.max(), 0.1)

    # Plot coordinates
    x = (cum_dist_m / cum_dist_m[-1] * pw + margin).astype(int)
    y_h = (plot_h - margin - height_cm / hmax * ph).astype(int)
    y_zero = plot_h - margin

    # Fill area
    pts_fill = np.array(list(zip(x, y_h)) + [(x[-1], y_zero), (x[0], y_zero)], dtype=np.int32)
    cv2.fillPoly(plot, [pts_fill], (0, 80, 0))
    # Height curve
    pts_curve = np.stack([x, y_h], axis=1)
    cv2.polylines(plot, [pts_curve], False, (0, 255, 0), 2, cv2.LINE_AA)

    # Centroid marker
    if area_cm2 > 0.01:
        cx_frac = cx_cm / (cum_dist_m[-1] * 100)
        cx_px = int(cx_frac * pw + margin)
        cy_px = int(plot_h - margin - cy_cm / hmax * ph)
        cv2.drawMarker(plot, (cx_px, cy_px), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)

    # Border + axis labels
    cv2.rectangle(plot, (margin, margin), (plot_w - margin, plot_h - margin), (80, 80, 80), 1)
    cv2.putText(plot, f"{hmax:.1f}cm", (2, margin + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    cv2.putText(plot, "0", (2, y_zero), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    dist_cm = cum_dist_m[-1] * 100
    cv2.putText(plot, f"{dist_cm:.0f}cm", (plot_w - margin - 30, plot_h - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # Stats
    cv2.putText(plot, f"Area: {area_cm2:.2f} cm2   Centroid: ({cx_cm:.1f}, {cy_cm:.1f}) cm",
                (margin, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return plot


def draw_polyline_on_image(img, points, color=(0, 255, 0), thickness=2):
    for pt in points:
        cv2.circle(img, pt, 4, (0, 0, 255), -1)
    if len(points) >= 2:
        cv2.polylines(img, [np.array(points, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)


# ── Mouse callback ────────────────────────────────────────────────────────────

class PolylineDrawer:
    def __init__(self):
        self.points = []
        self.done = False

    def mouse_cb(self, event, x, y, flags, param):
        if self.done:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(model, img0, img1, padder_cache, args):
    """Run stereo inference. Reuses padder if image size unchanged."""
    H, W = img0.shape[:2]
    t0 = torch.as_tensor(img0, device="cuda").float().permute(2, 0, 1).unsqueeze_(0)
    t1 = torch.as_tensor(img1, device="cuda").float().permute(2, 0, 1).unsqueeze_(0)

    key = (H, W)
    if padder_cache.get("key") != key:
        padder_cache["key"] = key
        padder_cache["padder"] = InputPadder(t0.shape, divis_by=32, force_square=False)
    padder = padder_cache["padder"]

    t0, t1 = padder.pad(t0, t1)
    with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
        disp = model.forward(t0, t1, iters=args.valid_iters, test_mode=True)
    disp = padder.unpad(disp.float())
    return disp.squeeze().cpu().numpy().clip(0, None)


def grab_stereo(cap, args):
    ret, frame = cap.read()
    if not ret:
        return None, None
    mid = frame.shape[1] // 2
    l, r = frame[:, :mid], frame[:, mid:]
    if args.swap_lr:
        l, r = r, l
    img0 = cv2.cvtColor(l, cv2.COLOR_BGR2RGB)
    img1 = cv2.cvtColor(r, cv2.COLOR_BGR2RGB)
    if args.scale != 1.0:
        img0 = cv2.resize(img0, fx=args.scale, fy=args.scale, dsize=None)
        img1 = cv2.resize(img1, dsize=(img0.shape[1], img0.shape[0]))
    return img0, img1


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    set_logging_format()
    set_seed(0)
    torch.autograd.set_grad_enabled(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    # Focal length at inference resolution
    capture_w = args.width // 2  # per-eye width
    f_px_capture = args.focal_px if args.focal_px else FOCAL_PX_AT_640 * (capture_w / 640.0)
    f_px = f_px_capture * args.scale  # at inference resolution
    logging.info(f"Focal length: {f_px:.1f}px (at inference res), baseline: {args.baseline_m*100:.0f}cm")

    # Load model
    logging.info(f"Loading model from {args.model_dir}")
    with open(f"{os.path.dirname(args.model_dir)}/cfg.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["valid_iters"] = args.valid_iters
    cfg["max_disp"] = args.max_disp
    model = torch.load(args.model_dir, map_location="cpu", weights_only=False)
    model.args.valid_iters = args.valid_iters
    model.args.max_disp = args.max_disp
    model.cuda().eval()
    logging.info("Model loaded")

    # Open camera
    cap = cv2.VideoCapture(args.dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not cap.isOpened():
        logging.error(f"Could not open /dev/video{args.dev}")
        sys.exit(1)

    padder_cache = {}

    # ── Phase 1: First inference + polyline drawing ───────────────────────
    logging.info("Capturing first frame...")
    img0, img1 = grab_stereo(cap, args)
    if img0 is None:
        logging.error("Could not read from camera")
        sys.exit(1)

    logging.info("Running first inference (may be slow)...")
    disp = run_inference(model, img0, img1, padder_cache, args)
    logging.info("Done. Draw polyline across the belt.")

    win_name = "Draw polyline (click=add, right-click=undo, ENTER=confirm)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    drawer = PolylineDrawer()
    cv2.setMouseCallback(win_name, drawer.mouse_cb)

    W_img = img0.shape[1]

    # Show only left image for polyline drawing, scaled up to 1280 wide
    vis_bgr = cv2.cvtColor(img0, cv2.COLOR_RGB2BGR)
    s = 1280 / vis_bgr.shape[1]
    display_base = cv2.resize(vis_bgr, (int(vis_bgr.shape[1] * s), int(vis_bgr.shape[0] * s)))

    while not drawer.done:
        display = display_base.copy()
        # Draw points directly in display space
        draw_polyline_on_image(display, drawer.points)
        cv2.imshow(win_name, display)
        key = cv2.waitKey(30) & 0xFF
        if key == 13 and len(drawer.points) >= 2:
            drawer.done = True
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    # Map display coords back to inference image coords
    poly_points = [(int(x / s), int(y / s)) for x, y in drawer.points]
    logging.info(f"Polyline: {len(poly_points)} points")
    cv2.destroyWindow(win_name)

    # ── Phase 2: Baseline capture ─────────────────────────────────────────
    logging.info("Press SPACE to capture baseline (empty belt)")
    win_name = "Press SPACE for baseline"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    baseline_depth = None
    cum_dist_px = None
    while baseline_depth is None:
        img0, img1 = grab_stereo(cap, args)
        if img0 is None:
            continue
        disp = run_inference(model, img0, img1, padder_cache, args)
        depth = disp_to_depth(disp, f_px, args.baseline_m)
        disp_color = vis_disparity(disp, color_map=cv2.COLORMAP_TURBO)

        vis = np.concatenate([img0, disp_color], axis=1)
        draw_polyline_on_image(vis, poly_points)
        draw_polyline_on_image(vis, [(x + W_img, y) for x, y in poly_points])
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        s_d = 1280 / vis_bgr.shape[1]
        display = cv2.resize(vis_bgr, (int(vis_bgr.shape[1] * s_d), int(vis_bgr.shape[0] * s_d)))

        # Show depth at polyline center for sanity check
        cd, dvals = sample_polyline(poly_points, depth)
        if len(dvals) > 0:
            mid_depth = dvals[len(dvals)//2]
            cv2.putText(display, f"Belt depth: {mid_depth*100:.1f}cm", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(win_name, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            cum_dist_px, baseline_depth = sample_polyline(poly_points, depth)
            if len(baseline_depth) == 0:
                logging.error("Polyline sampling failed")
                baseline_depth = None
            else:
                mean_belt_depth = np.median(baseline_depth)
                logging.info(f"Baseline: {len(baseline_depth)} samples, belt depth ~{mean_belt_depth*100:.1f}cm")
        elif key == ord("q"):
            cap.release()
            cv2.destroyAllWindows()
            return

    cv2.destroyWindow(win_name)

    # ── Phase 3: Live measurement ─────────────────────────────────────────
    logging.info("Live measurement. q=quit, r=recalibrate")
    win_main = "Stereo Measurement (q=quit, r=recalibrate)"
    mean_belt_depth = np.median(baseline_depth)

    while True:
        img0, img1 = grab_stereo(cap, args)
        if img0 is None:
            continue

        disp = run_inference(model, img0, img1, padder_cache, args)
        depth = disp_to_depth(disp, f_px, args.baseline_m)
        disp_color = vis_disparity(disp, color_map=cv2.COLORMAP_TURBO)

        _, cur_depth = sample_polyline(poly_points, depth)

        # Cross-section in real units
        area_cm2, cx_cm, cy_cm = compute_cross_section(
            cum_dist_px, baseline_depth, cur_depth, f_px, mean_belt_depth)

        # Main view
        vis = np.concatenate([img0, disp_color], axis=1)
        draw_polyline_on_image(vis, poly_points)
        draw_polyline_on_image(vis, [(x + W_img, y) for x, y in poly_points])
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)

        # HUD
        cv2.putText(vis_bgr, f"Area: {area_cm2:.2f} cm2  Centroid: ({cx_cm:.1f}, {cy_cm:.1f}) cm",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Profile plot
        m_per_px = mean_belt_depth / f_px
        cum_dist_m = cum_dist_px * m_per_px
        profile = draw_profile_plot(cum_dist_m, baseline_depth, cur_depth,
                                    area_cm2, cx_cm, cy_cm,
                                    plot_h=180, plot_w=vis_bgr.shape[1])

        combined = np.vstack([vis_bgr, profile])
        s_d = 1280 / combined.shape[1]
        display = cv2.resize(combined, (int(combined.shape[1] * s_d), int(combined.shape[0] * s_d)))
        cv2.imshow(win_main, display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            _, baseline_depth = sample_polyline(poly_points, depth)
            mean_belt_depth = np.median(baseline_depth)
            logging.info(f"Recalibrated — belt depth ~{mean_belt_depth*100:.1f}cm")
        elif key == ord("s") and args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            idx = len([f for f in os.listdir(args.save_dir) if f.endswith(".npy")])
            cv2.imwrite(f"{args.save_dir}/frame_{idx:04d}.png", display)
            np.savez(f"{args.save_dir}/frame_{idx:04d}_data.npz",
                     cum_dist_m=cum_dist_m, baseline=baseline_depth, current=cur_depth,
                     area_cm2=area_cm2, cx_cm=cx_cm, cy_cm=cy_cm)
            logging.info(f"Saved frame {idx}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
