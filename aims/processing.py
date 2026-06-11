import csv
import json
import math
import statistics
import uuid
from pathlib import Path

import cv2
import numpy as np


def analyze_image(
    image_path,
    result_dir,
    calibration_mm_per_px=None,
    min_area_px=250,
    threshold_mode="otsu",
    multi_particle=False,
):
    run_id = uuid.uuid4().hex[:12]
    run_dir = Path(result_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError("OpenCV could not read the uploaded image.")

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    denoised = cv2.bilateralFilter(gray, 7, 45, 45)
    background = cv2.medianBlur(denoised, 31)
    normalized = cv2.divide(denoised, background, scale=255)
    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)

    raw_masks = []
    if threshold_mode == "adaptive":
        raw_masks.append(
            cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 3
            )
        )
        raw_masks.append(
            cv2.adaptiveThreshold(
                cv2.GaussianBlur(gray, (5, 5), 0),
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                41,
                3,
            )
        )
    else:
        _, normalized_mask = cv2.threshold(
            blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        _, gray_mask = cv2.threshold(
            cv2.GaussianBlur(gray, (5, 5), 0),
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        raw_masks.extend([normalized_mask, gray_mask])

    kernel = np.ones((5, 5), np.uint8)
    binary = _choose_foreground_mask(raw_masks, min_area_px)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours = _segment_particles(closed, min_area_px, multi_particle)
    measurements = []
    overlays = _make_overlay_layers(original, contours)
    texture_source = cv2.equalizeHist(gray)

    for index, contour in enumerate(contours, start=1):
        measurements.append(
            _measure_particle(index, contour, gray, texture_source, calibration_mm_per_px)
        )

    summary = _summary_statistics(measurements)
    histograms = _histograms(measurements)
    images = _write_images(
        run_dir,
        {
            "original": original,
            "grayscale": gray,
            "binary": closed,
            **overlays,
        },
    )

    payload = {
        "run_id": run_id,
        "calibration_mm_per_px": calibration_mm_per_px,
        "particle_count": len(measurements),
        "measurements": measurements,
        "summary": summary,
        "histograms": histograms,
        "images": images,
    }
    measurements_path = run_dir / "measurements.json"
    measurements_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def analyze_surface_texture(image_path, result_dir, calibration_mm_per_px=None):
    run_id = uuid.uuid4().hex[:12]
    run_dir = Path(result_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError("OpenCV could not read the uploaded image.")

    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    roi_rect = _central_square_roi(gray.shape)
    x, y, size, _ = roi_rect
    roi = gray[y : y + size, x : x + size]
    denoised = cv2.bilateralFilter(roi, 7, 45, 45)
    background = cv2.GaussianBlur(denoised, (0, 0), 35)
    corrected = cv2.normalize(
        cv2.subtract(denoised, background) + 128, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    metrics, maps = _surface_texture_metrics(corrected)
    overlay = original.copy()
    cv2.rectangle(overlay, (x, y), (x + size, y + size), (0, 220, 255), 4)

    area_px = size * size
    scale = calibration_mm_per_px or 1.0
    measurement = {
        "id": 1,
        "analysis_type": "surface_texture",
        "surface_area": _round(area_px * scale * scale),
        "area_unit": "mm2" if calibration_mm_per_px else "px2",
        "roi_width": _round(size * scale),
        "roi_height": _round(size * scale),
        "length_unit": "mm" if calibration_mm_per_px else "px",
        **metrics,
        "bbox": [int(x), int(y), int(size), int(size)],
    }

    summary = {
        key: {"mean": value, "std": 0, "cv": 0, "min": value, "max": value}
        for key, value in metrics.items()
    }
    summary["surface_area"] = {
        "mean": measurement["surface_area"],
        "std": 0,
        "cv": 0,
        "min": measurement["surface_area"],
        "max": measurement["surface_area"],
    }
    histograms = {
        "texture_index": _single_histogram(maps["gradient_values"]),
        "roughness_index": _single_histogram(maps["laplacian_values"]),
        "intensity_distribution": _single_histogram(corrected.flatten()),
    }
    images = _write_images(
        run_dir,
        {
            "original": original,
            "grayscale": gray,
            "surface_roi": overlay,
            "illumination_corrected": corrected,
            "gradient_map": maps["gradient_map"],
            "laplacian_map": maps["laplacian_map"],
            "lbp_map": maps["lbp_map"],
        },
    )

    payload = {
        "run_id": run_id,
        "analysis_mode": "surface_texture",
        "calibration_mm_per_px": calibration_mm_per_px,
        "particle_count": 1,
        "measurements": [measurement],
        "summary": summary,
        "histograms": histograms,
        "images": images,
    }
    measurements_path = run_dir / "measurements.json"
    measurements_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _central_square_roi(shape):
    height, width = shape[:2]
    size = int(min(height, width) * 0.82)
    x = (width - size) // 2
    y = (height - size) // 2
    return x, y, size, size


def _surface_texture_metrics(gray_roi):
    sobel_x = cv2.Sobel(gray_roi, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray_roi, cv2.CV_64F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    laplacian = np.abs(cv2.Laplacian(gray_roi, cv2.CV_64F))
    lbp = _lbp_image(gray_roi)
    values = gray_roi.flatten()
    hist = np.bincount(values, minlength=256) / max(1, values.size)
    entropy = -float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
    contrast = float(np.std(gray_roi))
    roughness = float(np.mean(gradient))
    laplacian_energy = float(np.mean(laplacian))
    lbp_uniformity = float(np.sum((np.bincount(lbp.flatten(), minlength=256) / lbp.size) ** 2))
    texture_index = min(
        100.0,
        roughness * 0.16 + laplacian_energy * 0.22 + contrast * 0.28 + entropy * 4.5,
    )
    micro_texture_index = min(100.0, float(np.percentile(gradient, 90)) * 0.18 + entropy * 5)

    metrics = {
        "texture_index": _round(texture_index),
        "micro_texture_index": _round(micro_texture_index),
        "roughness_index": _round(roughness),
        "laplacian_energy": _round(laplacian_energy),
        "intensity_contrast": _round(contrast),
        "entropy": _round(entropy),
        "lbp_uniformity": _round(lbp_uniformity),
        "mean_intensity": _round(float(np.mean(gray_roi))),
    }
    maps = {
        "gradient_map": _normalize_map(gradient),
        "laplacian_map": _normalize_map(laplacian),
        "lbp_map": lbp,
        "gradient_values": gradient.flatten(),
        "laplacian_values": laplacian.flatten(),
    }
    return metrics, maps


def _lbp_image(gray):
    center = gray[1:-1, 1:-1]
    lbp = np.zeros_like(center, dtype=np.uint8)
    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray[1 + dy : gray.shape[0] - 1 + dy, 1 + dx : gray.shape[1] - 1 + dx]
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)
    return cv2.copyMakeBorder(lbp, 1, 1, 1, 1, cv2.BORDER_REPLICATE)


def _normalize_map(values):
    return cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _single_histogram(values):
    arr = np.array(values, dtype=float)
    counts, bins = np.histogram(arr, bins=10)
    return {"bins": [_round(v) for v in bins.tolist()], "counts": counts.astype(int).tolist()}


def _segment_particles(binary, min_area_px, multi_particle):
    if multi_particle:
        dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(binary, sure_fg)
        _, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        watershed_input = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(watershed_input, markers)
        contours = []
        for label in np.unique(markers):
            if label <= 1:
                continue
            mask = np.zeros(binary.shape, dtype=np.uint8)
            mask[markers == label] = 255
            found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours.extend(found)
    else:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    filtered = [c for c in contours if cv2.contourArea(c) >= min_area_px]
    if not multi_particle and filtered:
        filtered = [max(filtered, key=cv2.contourArea)]
    return sorted(filtered, key=cv2.contourArea, reverse=True)


def _choose_foreground_mask(raw_masks, min_area_px):
    candidates = []
    for binary in raw_masks:
        candidates.extend([binary, cv2.bitwise_not(binary)])
    best = candidates[0]
    best_score = -1
    image_area = binary.shape[0] * binary.shape[1]
    for candidate in candidates:
        contours, _ = cv2.findContours(candidate, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        areas = [cv2.contourArea(c) for c in contours]
        valid = [area for area in areas if min_area_px <= area <= image_area * 0.85]
        score = len(valid) * 1000000 + sum(valid)
        if score > best_score:
            best = candidate
            best_score = score
    return best


def _measure_particle(index, contour, gray, texture_source, calibration):
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull)) or 1.0
    hull_perimeter = float(cv2.arcLength(hull, True)) or 1.0
    x, y, w, h = cv2.boundingRect(contour)
    rect = cv2.minAreaRect(contour)
    feret = float(max(rect[1])) if rect[1][0] and rect[1][1] else float(max(w, h))
    min_feret = float(min(rect[1])) if rect[1][0] and rect[1][1] else float(min(w, h))
    equivalent_diameter = math.sqrt(4 * area / math.pi)
    circularity = 4 * math.pi * area / (perimeter * perimeter) if perimeter else 0
    compactness = perimeter * perimeter / area if area else 0
    solidity = area / hull_area
    convexity = hull_perimeter / perimeter if perimeter else 0
    aspect_ratio = w / h if h else 0
    major_axis, minor_axis, orientation = _ellipse_axes(contour, w, h)
    roundness = 4 * area / (math.pi * major_axis * major_axis) if major_axis else 0
    elongation = major_axis / minor_axis if minor_axis else 0
    flatness = minor_axis / major_axis if major_axis else 0
    shape_factor = area / (feret * feret) if feret else 0
    sphericity = math.sqrt(minor_axis / major_axis) if major_axis else 0
    angularity = _angularity_index(contour)
    texture = _texture_index(texture_source, contour)

    unit = "mm" if calibration else "px"
    area_unit = "mm2" if calibration else "px2"
    scale = calibration or 1.0

    return {
        "id": index,
        "area": _round(area * scale * scale),
        "area_unit": area_unit,
        "perimeter": _round(perimeter * scale),
        "perimeter_unit": unit,
        "circularity": _round(circularity),
        "aspect_ratio": _round(aspect_ratio),
        "solidity": _round(solidity),
        "convexity": _round(convexity),
        "equivalent_diameter": _round(equivalent_diameter * scale),
        "feret_diameter": _round(feret * scale),
        "min_feret_diameter": _round(min_feret * scale),
        "major_axis": _round(major_axis * scale),
        "minor_axis": _round(minor_axis * scale),
        "orientation_degrees": _round(orientation),
        "roundness": _round(roundness),
        "compactness": _round(compactness),
        "sphericity_approx": _round(sphericity),
        "shape_factor": _round(shape_factor),
        "elongation_ratio": _round(elongation),
        "flatness_ratio": _round(flatness),
        "angularity_index": _round(angularity),
        "texture_index": _round(texture["texture_index"]),
        "roughness_index": _round(texture["roughness_index"]),
        "entropy": _round(texture["entropy"]),
        "bbox": [int(x), int(y), int(w), int(h)],
    }


def _ellipse_axes(contour, w, h):
    if len(contour) >= 5:
        (_, _), axes, angle = cv2.fitEllipse(contour)
        major = float(max(axes))
        minor = float(min(axes))
        return major, minor, float(angle)
    return float(max(w, h)), float(min(w, h)), 0.0


def _angularity_index(contour):
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0.0
    approx = cv2.approxPolyDP(contour, 0.015 * perimeter, True)
    pts = contour[:, 0, :].astype(np.float32)
    if len(pts) < 6:
        return 0.0
    vectors = np.diff(np.vstack([pts, pts[0]]), axis=0)
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    changes = np.abs(np.diff(np.unwrap(np.append(angles, angles[0]))))
    curvature_score = float(np.percentile(changes, 90) * 100)
    corner_density = len(approx) / (perimeter / 100.0)
    return min(100.0, curvature_score + corner_density * 8)


def _texture_index(gray, contour):
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    laplacian = np.abs(cv2.Laplacian(gray, cv2.CV_64F))
    values = gray[mask == 255]
    if values.size == 0:
        return {"texture_index": 0, "roughness_index": 0, "entropy": 0}
    hist = np.bincount(values, minlength=256) / values.size
    entropy = -float(np.sum(hist[hist > 0] * np.log2(hist[hist > 0])))
    roughness = float(np.mean(gradient[mask == 255]))
    texture = roughness * 0.65 + float(np.mean(laplacian[mask == 255])) * 0.25 + entropy * 3
    return {
        "texture_index": min(100.0, texture / 4),
        "roughness_index": roughness,
        "entropy": entropy,
    }


def _make_overlay_layers(original, contours):
    contour_img = original.copy()
    hull_img = original.copy()
    box_img = original.copy()
    axes_img = original.copy()
    corners_img = original.copy()

    for contour in contours:
        cv2.drawContours(contour_img, [contour], -1, (0, 220, 255), 3)
        cv2.drawContours(hull_img, [cv2.convexHull(contour)], -1, (42, 255, 125), 3)
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect).astype(int)
        cv2.drawContours(box_img, [box], 0, (255, 178, 50), 3)
        _draw_feret_line(box_img, box)
        _draw_axes(axes_img, contour)
        approx = cv2.approxPolyDP(contour, 0.015 * cv2.arcLength(contour, True), True)
        for point in approx[:, 0, :]:
            cv2.circle(corners_img, tuple(point), 5, (70, 80, 255), -1)
        cv2.drawContours(corners_img, [contour], -1, (255, 255, 255), 2)

    return {
        "contour": contour_img,
        "convex_hull": hull_img,
        "bounding_feret": box_img,
        "major_minor_axes": axes_img,
        "angular_corners": corners_img,
    }


def _draw_feret_line(image, box):
    distances = []
    for i in range(4):
        for j in range(i + 1, 4):
            distances.append((np.linalg.norm(box[i] - box[j]), box[i], box[j]))
    _, p1, p2 = max(distances, key=lambda item: item[0])
    cv2.line(image, tuple(p1), tuple(p2), (255, 65, 120), 3)


def _draw_axes(image, contour):
    if len(contour) < 5:
        return
    center, axes, angle = cv2.fitEllipse(contour)
    cx, cy = center
    major, minor = max(axes) / 2, min(axes) / 2
    theta = math.radians(angle)
    major_vec = np.array([math.cos(theta), math.sin(theta)]) * major
    minor_vec = np.array([-math.sin(theta), math.cos(theta)]) * minor
    c = np.array([cx, cy])
    cv2.line(image, tuple((c - major_vec).astype(int)), tuple((c + major_vec).astype(int)), (255, 60, 60), 3)
    cv2.line(image, tuple((c - minor_vec).astype(int)), tuple((c + minor_vec).astype(int)), (60, 220, 255), 3)
    cv2.drawContours(image, [contour], -1, (255, 255, 255), 2)


def _write_images(run_dir, images):
    urls = {}
    for name, image in images.items():
        path = run_dir / f"{name}.png"
        cv2.imwrite(str(path), image)
        urls[name] = f"/outputs/results/{run_dir.name}/{name}.png"
    return urls


def _summary_statistics(measurements):
    keys = [
        "area",
        "perimeter",
        "circularity",
        "aspect_ratio",
        "solidity",
        "angularity_index",
        "texture_index",
        "feret_diameter",
    ]
    summary = {}
    for key in keys:
        values = [m[key] for m in measurements if isinstance(m.get(key), (int, float))]
        if not values:
            summary[key] = {"mean": 0, "std": 0, "cv": 0, "min": 0, "max": 0}
            continue
        mean = statistics.mean(values)
        std = statistics.pstdev(values) if len(values) > 1 else 0
        summary[key] = {
            "mean": _round(mean),
            "std": _round(std),
            "cv": _round((std / mean) * 100 if mean else 0),
            "min": _round(min(values)),
            "max": _round(max(values)),
        }
    return summary


def _histograms(measurements):
    hist = {}
    for key in ["feret_diameter", "angularity_index", "texture_index", "circularity"]:
        values = np.array([m[key] for m in measurements], dtype=float)
        if values.size == 0:
            hist[key] = {"bins": [], "counts": []}
            continue
        counts, bins = np.histogram(values, bins=min(8, max(1, values.size)))
        hist[key] = {
            "bins": [_round(v) for v in bins.tolist()],
            "counts": counts.astype(int).tolist(),
        }
    return hist


def export_csv(measurements_json):
    data = json.loads(Path(measurements_json).read_text(encoding="utf-8"))
    path = Path(measurements_json).with_suffix(".csv")
    rows = data["measurements"]
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows([{k: _export_value(v) for k, v in row.items()} for row in rows])
    return path


def export_excel(measurements_json):
    from openpyxl import Workbook

    data = json.loads(Path(measurements_json).read_text(encoding="utf-8"))
    path = Path(measurements_json).with_suffix(".xlsx")
    wb = Workbook()
    ws = wb.active
    ws.title = "Particle Measurements"
    rows = data["measurements"]
    if rows:
        ws.append(list(rows[0].keys()))
        for row in rows:
            ws.append([_export_value(value) for value in row.values()])
    summary = wb.create_sheet("Summary Statistics")
    summary.append(["Metric", "Mean", "Std", "CV (%)", "Min", "Max"])
    for metric, values in data["summary"].items():
        summary.append([metric, values["mean"], values["std"], values["cv"], values["min"], values["max"]])
    wb.save(path)
    return path


def export_pdf(measurements_json):
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.pdfgen import canvas

    data = json.loads(Path(measurements_json).read_text(encoding="utf-8"))
    path = Path(measurements_json).with_suffix(".pdf")
    c = canvas.Canvas(str(path), pagesize=letter)
    width, height = letter
    c.setFont("Helvetica-Bold", 16)
    c.drawString(0.75 * inch, height - 0.75 * inch, "Aggregate Image Measurement Report")
    c.setFont("Helvetica", 10)
    c.drawString(0.75 * inch, height - 1.05 * inch, f"Run ID: {data['run_id']}")
    c.drawString(0.75 * inch, height - 1.25 * inch, f"Particle count: {data['particle_count']}")
    y = height - 1.75 * inch
    c.setFont("Helvetica-Bold", 11)
    c.drawString(0.75 * inch, y, "Summary Statistics")
    y -= 0.25 * inch
    c.setFont("Helvetica", 8)
    for metric, values in data["summary"].items():
        c.drawString(
            0.75 * inch,
            y,
            f"{metric}: mean {values['mean']}, std {values['std']}, CV {values['cv']}%, range {values['min']} - {values['max']}",
        )
        y -= 0.18 * inch
    image_path = Path(measurements_json).parent / "contour.png"
    if not image_path.exists():
        image_path = Path(measurements_json).parent / "surface_roi.png"
    if image_path.exists():
        c.drawImage(str(image_path), 0.75 * inch, 0.8 * inch, width=4.8 * inch, preserveAspectRatio=True, mask="auto")
    c.save()
    return path


def _round(value):
    return round(float(value), 4)


def _export_value(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value)
    return value
