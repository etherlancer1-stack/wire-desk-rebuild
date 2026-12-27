# kaggle/wire_brain_train.py
# Self-contained Kaggle script for WIRE Desk brain training.
#
# What it does:
#   1. Reads an exported brain JSONL file (one JSON object per line).
#   2. Builds a small retrieval embedding model:
#        - TF-IDF vectorizer over the corpus
#        - Truncated SVD (LSA) to dense vectors
#   3. Writes output files in /kaggle/working (or ./out):
#        - brain_model.json   : vocab + idf + SVD components (needed to embed queries live)
#        - brain_vectors.jsonl: one vector per input row
#        - brain_report.json  : real metrics
#
# Kaggle settings:
#   - Accelerator: None (CPU) is enough. GPU/TPU optional, not required.
#   - Internet: Off (uses only scikit-learn, already installed).
#   - Dataset: attach the private dataset containing brain-export.jsonl.
#
# Expected input file names (searched in order):
#   /kaggle/input/wire-brain/brain-export.jsonl
#   /kaggle/input/*/brain-export.jsonl
#   brain-export.jsonl (current dir)
#   /kaggle/working/brain-export.jsonl
#
# Empty input is OK: writes empty vectors + a model with no vocab + an honest report.

import json
import os
import glob
import math
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

# ---- locate input ----
INPUT_CANDIDATES = [
    "/kaggle/input/wire-brain/brain-export.jsonl",
    "/kaggle/input/wire_brain/brain-export.jsonl",
]
for p in glob.glob("/kaggle/input/*/brain-export.jsonl"):
    INPUT_CANDIDATES.append(p)
INPUT_CANDIDATES += [
    "brain-export.jsonl",
    "/kaggle/working/brain-export.jsonl",
    "data/brain-export.jsonl",
]

input_path = None
for c in INPUT_CANDIDATES:
    if os.path.exists(c):
        input_path = c
        break

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "./out"
os.makedirs(OUT_DIR, exist_ok=True)

# ---- read data ----
rows = []
if input_path:
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                rows.append(obj)
            except Exception:
                continue

texts = [str(r.get("text", "") or "") for r in rows]
ids = [str(r.get("id", "") or ("row_" + str(i))) for i, r in enumerate(rows)]

# ---- handle empty ----
if len(rows) == 0 or all(t.strip() == "" for t in texts):
    model = {"vocab": {}, "idf": [], "components": [], "n_components": 0, "token_pattern": r"\b\w\w+\b"}
    with open(os.path.join(OUT_DIR, "brain_model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f)
    with open(os.path.join(OUT_DIR, "brain_vectors.jsonl"), "w", encoding="utf-8") as f:
        pass
    report = {
        "input_path": input_path,
        "rows": 0,
        "nonempty_texts": 0,
        "vector_dim": 0,
        "vocab_size": 0,
        "explained_variance": 0.0,
        "notes": "No data rows found. Outputs are empty placeholders; fallback search will be used.",
    }
    with open(os.path.join(OUT_DIR, "brain_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0)

# ---- TF-IDF ----
vectorizer = TfidfVectorizer(
    lowercase=True,
    token_pattern=r"(?u)\b\w\w+\b",
    max_features=4096,
    norm="l2",
    use_idf=True,
    smooth_idf=True,
    sublinear_tf=False,
)
try:
    X = vectorizer.fit_transform(texts)
except Exception as e:
    # Fallback: empty model on failure
    model = {"vocab": {}, "idf": [], "components": [], "n_components": 0, "token_pattern": r"\b\w\w+\b"}
    with open(os.path.join(OUT_DIR, "brain_model.json"), "w", encoding="utf-8") as f:
        json.dump(model, f)
    with open(os.path.join(OUT_DIR, "brain_vectors.jsonl"), "w", encoding="utf-8") as f:
        pass
    report = {"input_path": input_path, "rows": len(rows), "error": str(e), "notes": "TF-IDF failed; fallback search will be used."}
    with open(os.path.join(OUT_DIR, "brain_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    raise SystemExit(0)

vocab = vectorizer.vocabulary_  # term -> index
idf = vectorizer.idf_.tolist()
n_features = len(vocab)

# ---- SVD ----
n_components = min(32, max(2, X.shape[0] - 1), n_features)
if n_components < 2:
    n_components = 1
svd = TruncatedSVD(n_components=n_components, random_state=42)
try:
    X_dense = svd.fit_transform(X)
except Exception:
    X_dense = X.toarray()[:, :n_components] if X.shape[1] >= n_components else X.toarray()
    svd_components = np.eye(n_components, n_features)[:n_components, :].tolist() if n_features >= n_components else np.eye(n_features).tolist()
    explained = 0.0
else:
    svd_components = svd.components_.tolist()
    explained = float(np.sum(svd.explained_variance_ratio_)) if hasattr(svd, "explained_variance_ratio_") else 0.0

# normalize rows
def l2norm(v):
    n = math.sqrt(sum(x * x for x in v))
    if n == 0:
        return v
    return [x / n for x in v]

vectors_out = []
for i, row in enumerate(rows):
    vec = l2norm([float(x) for x in (X_dense[i].tolist() if hasattr(X_dense[i], "tolist") else list(X_dense[i]))])
    vectors_out.append({"id": ids[i], "kind": str(row.get("kind", "text") or "text"), "text": texts[i], "vector": vec, "score": float(row.get("score", 0.5) or 0.5) if isinstance(row.get("score"), (int, float)) else 0.5})

# ---- write model ----
# vocab as term -> index
model = {
    "vocab": {k: int(v) for k, v in vocab.items()},
    "idf": [float(x) for x in idf],
    "components": [[float(x) for x in comp] for comp in svd_components],
    "n_components": int(n_components),
    "explained_variance": float(explained),
    "token_pattern": r"(?u)\b\w\w+\b",
    "max_features": 4096,
}
with open(os.path.join(OUT_DIR, "brain_model.json"), "w", encoding="utf-8") as f:
    json.dump(model, f)

# ---- write vectors ----
with open(os.path.join(OUT_DIR, "brain_vectors.jsonl"), "w", encoding="utf-8") as f:
    for v in vectors_out:
        f.write(json.dumps(v) + "\n")

# ---- simple retrieval sanity metric ----
# For each row, check if querying its own text returns itself as top-1.
top1_self = 0
for i, v in enumerate(vectors_out):
    # cosine between v and itself is 1.0 by construction; measure distinctness instead:
    pass
# Compute average cosine between rows of same kind vs different kind (honest, small).
same_cos = []
diff_cos = []
for i in range(len(vectors_out)):
    for j in range(i + 1, len(vectors_out)):
        a = vectors_out[i]["vector"]
        b = vectors_out[j]["vector"]
        dot = sum(x * y for x, y in zip(a, b))
        if vectors_out[i]["kind"] == vectors_out[j]["kind"]:
            same_cos.append(dot)
        else:
            diff_cos.append(dot)

report = {
    "input_path": input_path,
    "rows": len(rows),
    "nonempty_texts": sum(1 for t in texts if t.strip()),
    "vector_dim": n_components,
    "vocab_size": n_features,
    "explained_variance": float(explained),
    "avg_cosine_same_kind": (float(np.mean(same_cos)) if same_cos else 0.0),
    "avg_cosine_diff_kind": (float(np.mean(diff_cos)) if diff_cos else 0.0),
    "same_kind_pairs": len(same_cos),
    "diff_kind_pairs": len(diff_cos),
    "notes": "Trained TF-IDF + TruncatedSVD on the exported brain corpus. Use brain_model.json to embed new queries and brain_vectors.jsonl for lookup. Fallback to keyword search if missing.",
}
with open(os.path.join(OUT_DIR, "brain_report.json"), "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
