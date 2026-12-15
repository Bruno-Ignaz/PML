"""Parse and summarize results of the anti-symmetry ablation (Paper Table 1).

Usage:
    python summarize_antisymmetry.py [--runs-dir runs] [--bundle]
"""

import argparse
import json
from pathlib import Path
import zipfile

RUN_CONFIGS = [
    ("anti_base", 1.0, 1.0, 8.46),
    ("anti_attr1.5", 1.5, 1.0, 41.05),
    ("anti_rep1.5", 1.0, 1.5, 46.28),
    ("anti_attr2.0", 2.0, 1.0, 86.16),
    ("anti_rep2.0", 1.0, 2.0, 112.84),
    ("anti_rep0.0", 1.0, 0.0, 177.14),
]


def load_run_results(run_dir: Path):
    config_path = run_dir / "config.json"
    eval_path = run_dir / "eval.jsonl"
    sample_path = run_dir / "samples" / "step_020000.png"

    config = None
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text())
        except Exception:
            config = None
    eval_steps = {}
    if eval_path.is_file():
        for line in eval_path.read_text().splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            step = entry.get("step")
            if step is not None:
                eval_steps[step] = entry

    return {
        "config": config,
        "eval_steps": eval_steps,
        "sample_exists": sample_path.is_file(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="runs", help="Directory containing run outputs")
    parser.add_argument("--bundle", action="store_true", help="Create submission archive of required artifacts")
    parser.add_argument("--bundle-out", default="antisymmetry_results.zip", help="Path for output submission archive")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    print("=" * 80)
    print(f"{'Run Name':<15} {'A':<5} {'R':<5} {'Paper FID':<12} {'FID (step 10k)':<16} {'FID standard (step 20k)':<25}")
    print("=" * 80)

    bundle_files = []
    for name, a, r, paper_fid in RUN_CONFIGS:
        run_path = runs_dir / name
        results = load_run_results(run_path)
        evals = results["eval_steps"]

        fid_10k = evals.get(10000, {}).get("fid_standard", float("nan"))
        fid_20k = evals.get(20000, {}).get("fid_standard", float("nan"))

        fid_10k_str = f"{fid_10k:.2f}" if fid_10k == fid_10k else "-"
        fid_20k_str = f"{fid_20k:.2f}" if fid_20k == fid_20k else "-"

        print(f"{name:<15} {a:<5.1f} {r:<5.1f} {paper_fid:<12.2f} {fid_10k_str:<16} {fid_20k_str:<25}")

        if (run_path / "config.json").is_file():
            bundle_files.append((run_path / "config.json", f"{name}/config.json"))
        if (run_path / "eval.jsonl").is_file():
            bundle_files.append((run_path / "eval.jsonl", f"{name}/eval.jsonl"))
        if (run_path / "samples" / "step_020000.png").is_file():
            bundle_files.append((run_path / "samples" / "step_020000.png", f"{name}/step_020000.png"))

    print("=" * 80)

    if args.bundle:
        if not bundle_files:
            print("No finished artifacts found to bundle.")
            return
        with zipfile.ZipFile(args.bundle_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for src, arc in bundle_files:
                zf.write(src, arcname=arc)
        print(f"Bundled {len(bundle_files)} artifacts into {args.bundle_out}")


if __name__ == "__main__":
    main()
