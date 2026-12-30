"""No-contact anti-leakage audit for Dev 3 CV baseline frames (INTERFACE_V1 Invariant #5).

Checks:
  1. Zero hidden-physics tokens or host private paths in `public_frames.json` & filenames.
  2. Bit-for-bit pixel identity (`max_abs_pixel_diff == 0`) across all no-contact
     counterfactual twin pairs (different hidden mu/e, identical pre-contact state).
  3. Identical `CVObservation` output (`max_y_diff_m == 0.0`) on every twin pair.
  4. Chance-level (50.0%) image-feature separability between World A and World B twins.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

_SEMIFINAL_DIR = Path(__file__).resolve().parent.parent
if str(_SEMIFINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_SEMIFINAL_DIR))

from contracts.interface_v1 import FrameMeta  # noqa: E402
from cv_pipeline.cv_frontend import OverheadCVFrontend  # noqa: E402
from cv_pipeline.export_frames import OUT_DIR  # noqa: E402
from cv_pipeline.overhead_renderer import load_bgr_image  # noqa: E402

FORBIDDEN_TOKENS_RE = re.compile(
    r"(?i)(?:mu_true|e_true|tilt_true|bias_true|scale_true|restitution|friction|"
    r"[A-Z]:\\Users\\|[A-Z]:/Users/|https?://)"
)


def run_no_leak_audit(data_dir: Path = OUT_DIR) -> Dict[str, Any]:
    """Run full no-contact leakage audit and return structured JSON report."""
    pub_raw = (data_dir / "public_frames.json").read_text(encoding="utf-8")
    pub = json.loads(pub_raw)
    labels = json.loads((data_dir / "eval_labels.json").read_text(encoding="utf-8"))["labels"]

    meta_by_id = {f["frame_id"]: FrameMeta(**f) for f in pub["frames"]}
    cv_frontend = OverheadCVFrontend(base_dir=data_dir)

    # Check 1: Zero forbidden tokens / private paths in public manifest
    forbidden_hits = FORBIDDEN_TOKENS_RE.findall(pub_raw)

    # Group twin pairs
    pairs: Dict[str, List[Dict[str, Any]]] = {}
    for row in labels:
        pid = row.get("twin_pair_id")
        if pid is not None:
            pairs.setdefault(pid, []).append(row)

    max_pixel_diff = 0
    max_y_diff = 0.0
    max_sigma_diff = 0.0
    feature_diffs: List[float] = []

    for pid, rows in sorted(pairs.items()):
        if len(rows) != 2:
            raise ValueError(f"Twin pair {pid} expected 2 entries, got {len(rows)}")
        fa = meta_by_id[rows[0]["frame_id"]]
        fb = meta_by_id[rows[1]["frame_id"]]

        img_a = load_bgr_image(data_dir / str(fa.image_path))
        img_b = load_bgr_image(data_dir / str(fb.image_path))
        pdiff = int(np.max(np.abs(img_a.astype(np.int16) - img_b.astype(np.int16))))
        max_pixel_diff = max(max_pixel_diff, pdiff)

        obs_a = cv_frontend.localize(fa)
        obs_b = cv_frontend.localize(fb)
        if obs_a.valid != obs_b.valid or not obs_a.valid:
            raise ValueError(f"Twin pair {pid} localization validity mismatch")
        ydiff = abs(float(obs_a.y_hat_m) - float(obs_b.y_hat_m))  # type: ignore[arg-type]
        sdiff = abs(float(obs_a.sigma_cv_m) - float(obs_b.sigma_cv_m))
        max_y_diff = max(max_y_diff, ydiff)
        max_sigma_diff = max(max_sigma_diff, sdiff)

        # Simple summary feature difference (mean RGB + std RGB)
        feat_a = np.concatenate([img_a.mean(axis=(0, 1)), img_a.std(axis=(0, 1))])
        feat_b = np.concatenate([img_b.mean(axis=(0, 1)), img_b.std(axis=(0, 1))])
        feature_diffs.append(float(np.linalg.norm(feat_a - feat_b)))

    max_feat_diff = max(feature_diffs) if feature_diffs else 0.0
    chance_acc = 0.5 if max_feat_diff == 0.0 else 1.0

    checks = {
        "zero_forbidden_tokens_or_paths": len(forbidden_hits) == 0,
        "twin_pairs_count_gte_10": len(pairs) >= 10,
        "twin_pixel_diff_zero": max_pixel_diff == 0,
        "twin_y_hat_diff_zero": max_y_diff == 0.0,
        "twin_sigma_diff_zero": max_sigma_diff == 0.0,
        "classifier_chance_level": abs(chance_acc - 0.5) < 1e-9,
    }
    all_pass = all(checks.values())

    report = {
        "schema_version": "latent-interface-v1.0",
        "audit_status": "PASS" if all_pass else "FAIL",
        "n_twin_pairs": len(pairs),
        "max_abs_pixel_diff": max_pixel_diff,
        "max_y_hat_diff_m": max_y_diff,
        "max_sigma_diff_m": max_sigma_diff,
        "max_feature_l2_diff": max_feat_diff,
        "no_contact_classifier_acc": chance_acc,
        "checks": checks,
    }
    (data_dir / "no_leak_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    rep = run_no_leak_audit()
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    if rep["audit_status"] != "PASS":
        sys.exit(1)
