from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .aml_mining import run_aml_analysis
from .boosting import run_boosting
from .config import PipelinePaths, ensure_output_dirs
from .gnn import run_gnn
from .trust_scoring import run_trust_scoring


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Integrated AML demo pipeline: TrustScore + Boosting + GNN + graph tracing."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for generated CSV reports. Default: ./output",
    )
    parser.add_argument(
        "--no-neo4j",
        action="store_true",
        help="Do not connect to Neo4j. Use cached trust/mining artefacts instead.",
    )
    parser.add_argument("--skip-trust", action="store_true", help="Reuse output/trust_scores_output.csv.")
    parser.add_argument("--skip-boosting", action="store_true", help="Reuse output/boosting_predictions.csv.")
    parser.add_argument("--skip-gnn", action="store_true", help="Do not run GNN; AML ensemble uses Boosting + Trust.")
    parser.add_argument(
        "--recompute-boosting",
        action="store_true",
        help="Run Boosting inference from cached features and model instead of using model/output model Boosting/final_output.csv.",
    )
    parser.add_argument(
        "--recompute-gnn",
        action="store_true",
        help="Run GNN inference even when output/gnn_predictions.csv already exists.",
    )
    parser.add_argument(
        "--gnn-batch-size",
        type=int,
        default=50000,
        help="GNN inference batch size.",
    )
    parser.add_argument(
        "--limit-motif-nodes",
        type=int,
        default=300,
        help="Only trace top-N suspicious nodes in Neo4j motif queries.",
    )
    return parser


def _require_existing(path: Path, step_name: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{step_name} was skipped but required file is missing: {path}")


def run_pipeline(args: argparse.Namespace) -> dict:
    paths = PipelinePaths()
    if args.output_dir is not None:
        paths = replace(paths, output_dir=args.output_dir)
    ensure_output_dirs(paths)

    use_neo4j = not args.no_neo4j
    print("=" * 72)
    print("AML DEMO PIPELINE")
    print("=" * 72)
    print(f"Output dir: {paths.output_dir}")
    print(f"Neo4j: {'enabled' if use_neo4j else 'disabled'}")

    if args.skip_trust:
        _require_existing(paths.trust_output_path, "Trust scoring")
        print(f"[Trust] Skipped, using: {paths.trust_output_path}")
        if use_neo4j:
            from .neo4j_features import export_account_features

            export_account_features(paths)
    else:
        run_trust_scoring(paths, use_neo4j=use_neo4j, fallback_to_cache=True)

    if args.skip_boosting:
        _require_existing(paths.boosting_output_path, "Boosting")
        print(f"[Boosting] Skipped, using: {paths.boosting_output_path}")
    else:
        run_boosting(paths, recompute=args.recompute_boosting or use_neo4j, use_neo4j_features=use_neo4j)

    include_gnn = not args.skip_gnn
    if args.skip_gnn:
        print("[GNN] Skipped; AML ensemble will use Boosting + Trust.")
    else:
        try:
            run_gnn(paths, recompute=args.recompute_gnn or use_neo4j, batch_size=args.gnn_batch_size)
        except ImportError as exc:
            include_gnn = False
            print(f"[GNN] {exc}")
            print("[GNN] Continuing with Boosting + Trust.")

    scores = run_aml_analysis(
        paths,
        use_neo4j=use_neo4j,
        limit_motif_nodes=args.limit_motif_nodes,
        include_gnn=include_gnn,
    )

    summary_path = paths.results_dir / "demo_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    print("\n" + "=" * 72)
    print("PIPELINE COMPLETE")
    print("=" * 72)
    print(f"Accounts scored:     {summary.get('accounts_scored', len(scores)):,}")
    print(f"Suspicious nodes:    {summary.get('suspicious_nodes', 0):,}")
    print(f"Critical nodes:      {summary.get('critical_nodes', 0):,}")
    print(f"Reports:             {paths.results_dir}")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_pipeline(args)
        return 0
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
