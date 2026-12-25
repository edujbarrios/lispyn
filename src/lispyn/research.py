"""Small, offline experiment primitives. All models and embeddings are caller supplied."""
from itertools import product
import math
from string import Formatter

import numpy as np


def prompt_template(template, fields):
    """Render plain named placeholders without attribute lookup or evaluation."""
    parts = []
    for literal, key, spec, conversion in Formatter().parse(template):
        parts.append(literal)
        if key is not None:
            if not key.isidentifier() or spec or conversion:
                raise ValueError("Use simple named placeholders only")
            parts.append(str(fields[key]))
    return "".join(parts)


def evaluate_prompts(prompts, generate, score):
    rows = []
    for prompt in prompts:
        reply = generate(prompt)
        rows.append(dict(prompt=prompt, reply=reply, score=score(prompt, reply)))
    return rows


def chunk_text(text, size, overlap=0):
    if not isinstance(text, str) or not 0 <= overlap < size:
        raise ValueError("Expected text and 0 <= overlap < size")
    chunks = []
    for i in range(0, len(text), size - overlap):
        chunks.append(text[i:i+size])
        if i + size >= len(text):
            break
    return chunks


def semantic_search(query, vectors, k=3):
    q, x = np.asarray(query, dtype=float), np.asarray(vectors, dtype=float)
    if q.ndim != 1 or x.ndim != 2 or x.shape[1] != q.size or k < 1:
        raise ValueError("Expected a query, matching row embeddings and positive k")
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(q)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Embeddings must have finite, nonzero norms")
    scores = (x @ q) / norms
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k]]


def optimize_trial(objective, params):
    score = float(objective(dict(params)))
    if not math.isfinite(score):
        raise ValueError("Objective must be finite")
    return {"parameters": dict(params), "score": score}


def hyperparameter_search(objective, grid, mode="min", limit=64):
    if mode not in ("min", "max") or not grid or not all(isinstance(v, (list, tuple)) and v for v in grid.values()):
        raise ValueError("Use min/max and a nonempty grid of choices")
    if math.prod(map(len, grid.values())) > limit:
        raise ValueError("Grid exceeds trial limit")
    rows = [optimize_trial(objective, dict(zip(grid, values))) for values in product(*grid.values())]
    return sorted(rows, key=lambda row: row["score"], reverse=mode == "max")


def augment_images(images, transform):
    return [transform(image) for image in images]


def visualize_features(features):
    from matplotlib.figure import Figure
    data = np.asarray(features, dtype=float)
    if data.ndim != 2:
        raise ValueError("Expected a feature matrix")
    fig = Figure()
    ax = fig.subplots()
    fig.colorbar(ax.imshow(data, aspect="auto"), ax=ax)
    return fig


def feature_importance(attributions):
    data = np.asarray(attributions, dtype=float)
    if data.ndim != 2 or not data.size or not np.isfinite(data).all():
        raise ValueError("Expected finite sample-by-feature attributions")
    return np.abs(data).mean(axis=0).tolist()


def explain_prediction(predict, sample, baseline):
    """Signed score difference when replacing each feature by its reference."""
    x = np.asarray(sample, dtype=float)
    ref = np.asarray(baseline, dtype=float)
    if x.ndim != 1 or ref.shape != x.shape:
        raise ValueError("Expected matching feature vectors")
    original = float(predict(x.copy()))
    effects = []
    for i in range(len(x)):
        masked = x.copy()
        masked[i] = ref[i]
        effects.append(original - float(predict(masked)))
    return effects


def _series(values, minimum=1):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size < minimum or not np.isfinite(x).all():
        raise ValueError("Expected a finite series of sufficient length")
    return x


def forecast_report(actual, predicted):
    a, b = _series(actual), _series(predicted)
    if a.shape != b.shape:
        raise ValueError("Forecast and observations must align")
    return dict(mae=float(np.abs(a-b).mean()), rmse=float(np.sqrt(np.mean((a-b)**2))))


def walk_forward_validation(values, initial, horizon, forecast):
    x = _series(values)
    if min(initial, horizon) < 1 or initial + horizon > len(x):
        raise ValueError("At least one complete forecast window is required")
    return [dict(start=i, **forecast_report(x[i:i+horizon], forecast(x[:i].copy(), horizon)))
            for i in range(initial, len(x)-horizon+1, horizon)]


def compare_distributions(left, right):
    a, b = _series(left), _series(right)
    points = np.union1d(a, b)
    def cdf(x):
        return np.searchsorted(np.sort(x), points, side="right") / len(x)
    return dict(mean_difference=float(a.mean()-b.mean()), ks_distance=float(np.max(abs(cdf(a)-cdf(b)))))


def effect_size(left, right):
    a, b = _series(left, 2), _series(right, 2)
    variance = ((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2)
    if not variance:
        raise ValueError("Pooled variance must be positive")
    return float((a.mean()-b.mean()) / math.sqrt(variance))
