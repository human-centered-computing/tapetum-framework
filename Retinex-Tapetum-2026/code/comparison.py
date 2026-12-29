"""Two-model metric comparisons; never modify benchmark metrics."""
import csv
import html
import math
import runpy
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

MODELS = (
    "RetinexNet", "RetinexNet-3C-Basic", "RetinexNet-Refinement", "RetinexNet-3C",
    "Retinex-Tapetum-Basic", "Retinex-Tapetum-Basic-0-1",
    "Retinex-Tapetum-Basic-Attention", "Retinex-Tapetum-Basic-Amplification",
    "Retinex-Tapetum", "Retinex-Tapetum-Basic-Sequence", "Retinex-Tapetum-Sequence",
)
DATASETS = {"LOL-v1": 15, "LOL-v2-Real_captured": 100,
            "LOL-v2-Synthetic": 100, "UHD-LL down4": 150}
QUALITY = ("psnr", "ssim", "lpips")
MODES = ("Average", "All", "PSNR", "SSIM", "LPIPS", "Noise")


def flat_mask(x):
    """Same flat-area mask as the established benchmark protocol."""
    s = gaussian_filter(x.astype("float64"), sigma=(3, 3, 0))
    gy, gx = np.gradient(s, axis=(0, 1))
    g = np.sqrt(np.mean(gx**2 + gy**2, axis=2)) / np.maximum(s.mean(axis=2), .05)
    e = np.ones(g.shape, bool)
    e[:7] = False
    e[-7:] = False
    e[:, :7] = False
    e[:, -7:] = False
    if not e.any():
        raise ValueError("Noise needs >14px")
    return e & (g <= np.quantile(g[e], .2))


def noise(x, mask):
    """Relative luminance local-residual RMS, not pure sensor noise."""
    y = x @ np.array([.299, .587, .114], dtype=np.float32) if x.shape[-1] == 3 else x[..., 0]
    local = uniform_filter(y, 15, mode="constant")
    return float(100 * np.sqrt(np.mean(((y - local) / np.maximum(local, .05))[mask]**2)))


def _load(path):
    x = np.load(path, allow_pickle=False)
    if x.ndim != 3 or x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError(f"Invalid RGB array: {path}")
    return x


def _results(folder):
    for name in ("complete.json", "per_image.csv", "Images"):
        if not (folder / name).exists():
            raise FileNotFoundError(f"Incomplete result: {folder / name}")
    with (folder / "per_image.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["image"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate image identifiers")
    if any(not key or Path(key).name != key or key in (".", "..") for key in result):
        raise ValueError("Invalid image identifier")
    return result


def _saved(row, metric):
    value = row.get(metric)
    if value is None or value == "":
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _compare_saved(actual, row, metric, key, model):
    saved = _saved(row, metric)
    if saved is None:
        return None
    # Float32 and GPU/CPU LPIPS differences are bounded tolerantly.
    atol = 1e-5 if metric == "lpips" else 1e-6
    if not np.isclose(actual, saved, rtol=1e-5, atol=atol):
        raise ValueError(f"{key} {model} {metric}: recalculated {actual}, saved {saved}")
    return abs(actual - saved)


def _enhanced_folder(root):
    return root / "Enhanced" if (root / "Enhanced" / "complete.json").is_file() else root


def analyze(root, model, dataset, evaluate_path=None, device=None, save=True, show=True, reference="RetinexNet", mode="Average"):
    """Compare identical paired test images; select mode for averages or deterioration.

    Benchmark-quality scores use the exact same exported PNG/MetricEngine convention.
    Existing benchmark CSVs and checkpoints remain read-only.
    """
    if model not in MODELS or reference not in MODELS or dataset not in DATASETS:
        raise ValueError("Select a supported model and paired dataset")
    if mode not in MODES:
        raise ValueError("Select a supported comparison mode")
    if model == reference:
        raise ValueError("Select two distinct models")
    root = Path(root)
    reference_root = root / reference / dataset
    result_root = root / model / dataset
    original, selected = _enhanced_folder(reference_root), _enhanced_folder(result_root)
    base_csv, model_csv = _results(original), _results(selected)
    expected = DATASETS[dataset]
    if set(base_csv) != set(model_csv) or len(base_csv) != expected:
        raise ValueError("Test identifiers or expected count differ")
    rows = []
    errors = {m: [] for m in ("enhanced-noise", *QUALITY)}
    inputs = {}
    for key in base_csv:
        if mode in ("PSNR", "SSIM", "LPIPS", "Noise"):
            metric = "enhanced-noise" if mode == "Noise" else mode.lower()
            score_a, score_b = _saved(base_csv[key], metric), _saved(model_csv[key], metric)
            if score_a is None or score_b is None:
                raise ValueError(f"Missing recorded {metric}: {key}")
            worse = score_b > score_a if mode in ("LPIPS", "Noise") else score_b < score_a
            if not worse:
                continue
        a, b = original / "Images" / key, selected / "Images" / key
        low, normal = _load(a / "Input.npy"), _load(a / "Normal.npy")
        if not np.array_equal(low, _load(b / "Input.npy")) or not np.array_equal(normal, _load(b / "Normal.npy")):
            raise ValueError(f"Unmatched input or normal: {key}")
        old, new = _load(a / "Enhanced.npy"), _load(b / "Enhanced.npy")
        if not low.shape == normal.shape == old.shape == new.shape:
            raise ValueError(f"Shape mismatch: {key}")
        mask = flat_mask(low)
        ni, ng, no, nn = [noise(np.clip(x, 0, 1), mask) for x in (low, normal, old, new)]
        for value, saved, name in ((no, base_csv[key], reference), (nn, model_csv[key], model)):
            err = _compare_saved(value, saved, "enhanced-noise", key, name)
            if err is not None:
                errors["enhanced-noise"].append(err)
        if mode == "Noise" and nn <= no:
            raise ValueError(f"Recomputed Noise disagrees with recorded filter: {key}")
        rows.append({"Görüntü": key, "Input": ni, "Normal": ng, reference: no,
                     model: nn, "Δ Noise₁": ng-ni, "Δ Noise₂": nn-no,
                     "Normal referansa uzaklık değişimi": abs(nn-ng)-abs(no-ng)})
        inputs[key] = (a, b)
    if rows:
        evaluator = Path(evaluate_path) if evaluate_path else Path(__file__).parent / "RetinexNet" / "evaluate.py"
        ev = runpy.run_path(str(evaluator))
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        engine = ev["MetricEngine"](QUALITY, device=device)
        rgb = ev["rgb"]
        for row in rows:
            key = row["Görüntü"]
            a, b = inputs[key]
            gt, low = rgb(a / "Normal.png"), rgb(a / "Input.png")
            if not np.array_equal(gt, rgb(b / "Normal.png")) or not np.array_equal(low, rgb(b / "Input.png")):
                raise ValueError(f"Unmatched exported PNG: {key}")
            scores_a = engine.score(rgb(a / "Enhanced.png"), low, gt)
            scores_b = engine.score(rgb(b / "Enhanced.png"), low, gt)
            for metric, label in zip(QUALITY, ("Δ PSNR ↑", "Δ SSIM ↑", "Δ LPIPS ↓")):
                for score, saved, name in ((scores_a[metric], base_csv[key], reference),
                                            (scores_b[metric], model_csv[key], model)):
                    err = _compare_saved(score, saved, metric, key, name)
                    if err is not None:
                        errors[metric].append(err)
                row[label] = scores_b[metric] - scores_a[metric]
        if mode == "PSNR":
            rows.sort(key=lambda row: row["Δ PSNR ↑"])
        elif mode == "SSIM":
            rows.sort(key=lambda row: row["Δ SSIM ↑"])
        elif mode == "LPIPS":
            rows.sort(key=lambda row: row["Δ LPIPS ↓"], reverse=True)
        elif mode == "Noise":
            rows.sort(key=lambda row: row["Δ Noise₂"], reverse=True)
        direction = {"PSNR": ("Δ PSNR ↑", -1), "SSIM": ("Δ SSIM ↑", -1),
                     "LPIPS": ("Δ LPIPS ↓", 1)}
        if mode in direction:
            metric_label, sign = direction[mode]
            if any(row[metric_label] * sign <= 0 for row in rows):
                raise ValueError(f"Recomputed {mode} disagrees with recorded filter")
    headers = ["Görüntü", "Input", "Normal", reference, model, "Δ Noise₁", "Δ Noise₂",
               "Δ PSNR ↑", "Δ SSIM ↑", "Δ LPIPS ↓"]
    near = sum(row["Normal referansa uzaklık değişimi"] < 0 for row in rows)
    print(f"{reference} → {model} | {dataset} | {mode}: {len(rows)}/{expected} görüntü; {near}/{len(rows)} normal noise ölçümüne yaklaşan.")
    print("Kayıtlı ölçümlere göre maksimum yeniden hesaplama farkları:",
          {name: max(vals) if vals else None for name, vals in errors.items()})
    pair = f"{reference}__vs__{model}"
    comparisons = [folder / "Compare" / mode / pair
                   for folder in (reference_root, result_root)]
    if mode == "Average":
        output_rows = [{"Görüntü": f"Ortalama ({len(rows)})",
                        **{header: float(np.mean([row[header] for row in rows]))
                           for header in headers[1:] + ["Normal referansa uzaklık değişimi"]}}]
    else:
        output_rows = rows
    if show:
        _display(output_rows, headers, inputs, model, reference=reference,
                 show=True, montage=mode != "Average")
    if save:
        for index, comparison in enumerate(comparisons):
            comparison.mkdir(parents=True, exist_ok=True)
            if mode == "Average":
                pass
            elif index == 0:
                _display(rows, headers, inputs, model, reference=reference,
                         visual_dir=comparison / "Visuals", show=False)
            else:
                visuals = comparison / "Visuals"
                visuals.mkdir(parents=True, exist_ok=True)
                source = comparisons[0] / "Visuals"
                expected_names = {row["Görüntü"] + ".png" for row in rows}
                for name in expected_names:
                    temp_visual = (visuals / name).with_suffix(".tmp")
                    shutil.copyfile(source / name, temp_visual)
                    temp_visual.replace(visuals / name)
                for previous in visuals.glob("*.png"):
                    if previous.name not in expected_names and previous.is_file():
                        previous.unlink()
            out = comparison / ("noise_reference_comparison.csv" if mode == "Noise" else "comparison.csv")
            temp = out.with_suffix(".tmp")
            with temp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers + ["Normal referansa uzaklık değişimi"])
                writer.writeheader()
                writer.writerows(output_rows)
            temp.replace(out)
            print("Analiz kaydı:", out)
    return output_rows


def _display(rows, headers, inputs, model, visual_dir=None, show=True, reference="RetinexNet", montage=True):
    from PIL import Image, ImageDraw
    if show:
        from IPython.display import HTML, display
    if visual_dir is not None:
        visual_dir.mkdir(parents=True, exist_ok=True)
    parts = ["<table><thead><tr>" + "".join(f"<th>{html.escape(x)}</th>" for x in headers) + "</tr></thead><tbody>"]
    for row in rows:
        values = []
        for i, key in enumerate(headers):
            value = row[key]
            text = str(value) if i == 0 else (f"{value:+.3f}" if i >= 8 else f"{value:+.2f}" if i >= 5 else f"{value:.2f}")
            values.append(f"<td>{html.escape(text)}</td>")
        bold = ' style="font-weight:bold"' if row["Δ Noise₁"] < 0 else ""
        parts.append(f"<tr{bold}>" + "".join(values) + "</tr>")
    parts.append("</tbody></table>")
    if show:
        display(HTML("".join(parts)))
        print(f"Δ Noise₁ = Normal − Input | Δ Noise₂ = {model} − {reference}")
    if not montage:
        return
    for row in rows:
        a, b = inputs[row["Görüntü"]]
        paths = (a / "Input.png", a / "Enhanced.png", b / "Enhanced.png", a / "Normal.png")
        labels = ("Input", reference, model, "Normal")
        canvas = Image.new("RGB", (1280, 288), "white")
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 5), f"Image {row['Görüntü']} | delta PSNR {row['Δ PSNR ↑']:+.2f} | delta SSIM {row['Δ SSIM ↑']:+.3f} | delta LPIPS {row['Δ LPIPS ↓']:+.3f}", fill="black")
        for j, (path, label, noise_header) in enumerate(zip(paths, labels, ("Input", reference, model, "Normal"))):
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((312, 230), Image.Resampling.LANCZOS)
                canvas.paste(image, (j * 320 + (320-image.width)//2, 54))
            draw.text((j*320+5, 30), f"{label} | Noise {row[noise_header]:.2f}", fill="black")
        if visual_dir is not None:
            path = visual_dir / (row["Görüntü"] + ".png")
            temp = path.with_suffix(".tmp")
            canvas.save(temp, format="PNG")
            temp.replace(path)
        if show:
            display(canvas)
    if visual_dir is not None:
        expected = {row["Görüntü"] + ".png" for row in rows}
        for previous in visual_dir.glob("*.png"):
            if previous.name not in expected and previous.is_file():
                previous.unlink()  # only stale generated diagnostic montages
        print(f"{len(rows)} karşılaştırma görseli kaydedildi: {visual_dir}")
