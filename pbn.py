import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


DEFAULT_PBN_SETTINGS: Dict[str, Any] = {
    "version": "1.0",
    "enabled": True,
    "output_subdir": "pbn",
    "palette_size": 12,

    "auto_phase": {
        "enabled": True,
        "max_regions_phase1": 1200,
        "min_avg_region_area_phase1_px": 450.0,
    },

    "phase1": {
        "threshold": 200,
        "close_kernel": 3,
        "close_iterations": 1,
        "open_kernel": 0,
        "open_iterations": 0,
        "min_region_area_px": 180,
        "min_text_area_px": 900,
        "font_scale_base": 0.45,
        "font_thickness": 1,
    },

    "phase2": {
        "threshold": 200,
        "close_kernel": 5,
        "close_iterations": 2,
        "open_kernel": 3,
        "open_iterations": 1,
        "min_region_area_px": 260,
        "min_text_area_px": 1200,
        "font_scale_base": 0.55,
        "font_thickness": 1,
    },

    "kmeans": {
        "enabled": True,
        "seed": 1337,
        "max_iter": 25,
        "attempts": 3,
    },
}


def _deep_merge_dict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def ensure_pbn_settings_file(path: Path) -> None:
    if path.exists():
        return
    path.write_text(json.dumps(DEFAULT_PBN_SETTINGS, ensure_ascii=False, indent=2), encoding="utf-8")


def load_pbn_settings(project_dir: Path | None = None) -> Dict[str, Any]:
    candidates: List[Path] = []
    if project_dir:
        candidates.append(project_dir / "pbn_settings.json")
    candidates.append(Path.cwd() / "pbn_settings.json")

    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                return _deep_merge_dict(DEFAULT_PBN_SETTINGS, data)
            except Exception:
                return dict(DEFAULT_PBN_SETTINGS)

    ensure_pbn_settings_file(Path.cwd() / "pbn_settings.json")
    return dict(DEFAULT_PBN_SETTINGS)


def _prepare_line_mask(
    gray: np.ndarray,
    *,
    threshold: int,
    close_kernel: int,
    close_iterations: int,
    open_kernel: int,
    open_iterations: int,
) -> np.ndarray:
    _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)  # lines -> 255
    line_mask = bw

    if open_kernel > 0 and open_iterations > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_kernel, open_kernel))
        line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_OPEN, k, iterations=int(open_iterations))

    if close_kernel > 0 and close_iterations > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        line_mask = cv2.morphologyEx(line_mask, cv2.MORPH_CLOSE, k, iterations=int(close_iterations))

    return line_mask


def _connected_regions(fill_mask: np.ndarray) -> Tuple[np.ndarray, int, int]:
    num, labels = cv2.connectedComponents(fill_mask, connectivity=8)
    bg_label = int(labels[0, 0])
    return labels, int(num), bg_label


def _kmeans_assignments(features: np.ndarray, k: int, *, seed: int, max_iter: int, attempts: int) -> np.ndarray:
    if len(features) == 0:
        return np.array([], dtype=np.int32)

    samples = features.astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, int(max_iter), 0.01)
    flags = cv2.KMEANS_PP_CENTERS

    cv2.setRNGSeed(int(seed))
    _, labels, _ = cv2.kmeans(samples, int(k), None, criteria, int(attempts), flags)
    return labels.flatten().astype(np.int32)


def generate_pbn_overlay(
    *,
    input_png: Path,
    output_png: Path,
    metrics_json: Path,
    settings: Dict[str, Any],
    phase: str,
) -> Dict[str, Any]:
    phase_cfg = settings.get(phase, {})
    threshold = int(phase_cfg.get("threshold", 200))
    close_kernel = int(phase_cfg.get("close_kernel", 3))
    close_iterations = int(phase_cfg.get("close_iterations", 1))
    open_kernel = int(phase_cfg.get("open_kernel", 0))
    open_iterations = int(phase_cfg.get("open_iterations", 0))
    min_region_area_px = int(phase_cfg.get("min_region_area_px", 180))
    min_text_area_px = int(phase_cfg.get("min_text_area_px", 900))
    font_scale_base = float(phase_cfg.get("font_scale_base", 0.45))
    font_thickness = int(phase_cfg.get("font_thickness", 1))

    palette_size = int(settings.get("palette_size", 12))
    palette_size = max(2, min(64, palette_size))

    gray = cv2.imread(str(input_png), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise RuntimeError(f"Could not read image: {input_png}")

    h, w = gray.shape[:2]

    line_mask = _prepare_line_mask(
        gray,
        threshold=threshold,
        close_kernel=close_kernel,
        close_iterations=close_iterations,
        open_kernel=open_kernel,
        open_iterations=open_iterations,
    )

    fill_mask = cv2.bitwise_not(line_mask)
    labels, num_labels, bg_label = _connected_regions(fill_mask)

    regions: List[Dict[str, Any]] = []
    total_region_area = 0

    for lab in range(1, num_labels):
        if lab == bg_label:
            continue
        mask = (labels == lab)
        area = int(mask.sum())
        if area < min_region_area_px:
            continue
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        total_region_area += area
        cx = float(xs.mean()) / max(1.0, w)
        cy = float(ys.mean()) / max(1.0, h)
        regions.append({"lab": lab, "area": area, "cx": cx, "cy": cy})

    n_regions = len(regions)
    avg_area = float(total_region_area) / max(1, n_regions)

    kmeans_cfg = settings.get("kmeans", {})
    use_kmeans = bool(kmeans_cfg.get("enabled", True)) and n_regions >= palette_size

    if use_kmeans:
        feats = np.array([[math.log(max(1, r["area"])), r["cx"], r["cy"]] for r in regions], dtype=np.float32)
        km_labels = _kmeans_assignments(
            feats,
            palette_size,
            seed=int(kmeans_cfg.get("seed", 1337)),
            max_iter=int(kmeans_cfg.get("max_iter", 25)),
            attempts=int(kmeans_cfg.get("attempts", 3)),
        )
        for r, kl in zip(regions, km_labels):
            r["color_id"] = int(kl) + 1
    else:
        regions_sorted = sorted(regions, key=lambda x: x["area"], reverse=True)
        for i, r in enumerate(regions_sorted):
            r["color_id"] = (i % palette_size) + 1
        regions = regions_sorted

    out = np.full((h, w), 255, dtype=np.uint8)
    out[line_mask > 0] = 0

    placed = 0
    skipped_small_for_text = 0

    for r in regions:
        area = int(r["area"])
        if area < min_text_area_px:
            skipped_small_for_text += 1
            continue

        lab = int(r["lab"])
        region_mask = np.zeros((h, w), dtype=np.uint8)
        region_mask[labels == lab] = 255

        dist = cv2.distanceTransform(region_mask, distanceType=cv2.DIST_L2, maskSize=5)
        _, maxVal, _, maxLoc = cv2.minMaxLoc(dist)
        if maxVal <= 0:
            continue

        text_num = str(int(r["color_id"]))
        scale = font_scale_base * float(np.clip(math.sqrt(area) / 60.0, 0.75, 1.8))
        (tw, th), _ = cv2.getTextSize(text_num, cv2.FONT_HERSHEY_SIMPLEX, scale, font_thickness)
        x = int(maxLoc[0] - tw / 2)
        y = int(maxLoc[1] + th / 2)
        x = max(0, min(w - tw - 1, x))
        y = max(th + 1, min(h - 2, y))

        cv2.putText(out, text_num, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, font_thickness, cv2.LINE_AA)
        placed += 1

    output_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_png), out)

    metrics = {
        "input": str(input_png),
        "output": str(output_png),
        "phase": phase,
        "image_size": {"w": w, "h": h},
        "palette_size": palette_size,
        "regions_detected_raw": int(max(0, num_labels - 1)),
        "regions_used": int(n_regions),
        "avg_region_area_px": float(avg_area),
        "numbers_placed": int(placed),
        "numbers_skipped_small_for_text": int(skipped_small_for_text),
    }
    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def choose_pbn_phase(metrics_phase1: Dict[str, Any], settings: Dict[str, Any]) -> str:
    auto = settings.get("auto_phase", {}) or {}
    if not bool(auto.get("enabled", True)):
        return "phase1"

    max_regions = int(auto.get("max_regions_phase1", 1200))
    min_avg_area = float(auto.get("min_avg_region_area_phase1_px", 450.0))

    regions_used = int(metrics_phase1.get("regions_used", 0))
    avg_area = float(metrics_phase1.get("avg_region_area_px", 0.0))

    if regions_used > max_regions:
        return "phase2"
    if avg_area < min_avg_area:
        return "phase2"
    return "phase1"