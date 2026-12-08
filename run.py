from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data_audit import run_audit
from src.data_prepare import run_prepare
from src.pipeline import run_evaluate, run_predict, run_selftest, run_train
from src.utils import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Small Object Detection in Aerial Traffic Images (VisDrone2019-DET Pipeline)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_audit = sub.add_parser("audit", help="Audit raw VisDrone dataset and manifests")
    p_audit.add_argument("--config", default="configs/project.yaml")

    p_prep = sub.add_parser("prepare", help="Prepare YOLO labels, splits.csv, and gt_records.json")
    p_prep.add_argument("--config", default="configs/project.yaml")

    p_self = sub.add_parser("selftest", help="Run project-specific conversion and evaluator sanity tests")
    p_self.add_argument("--config", default="configs/project.yaml")

    p_train = sub.add_parser("train", help="Train YOLO baseline or smoke test")
    p_train.add_argument("--config", default="configs/project.yaml")
    p_train.add_argument("--experiment", default="baseline")
    p_train.add_argument("--run-id", required=True)
    p_train.add_argument("--smoke-test", action="store_true")
    p_train.add_argument("--resume", action="store_true")

    p_eval = sub.add_parser("evaluate", help="Evaluate on validation or holdout test-dev")
    p_eval.add_argument("--config", default="configs/project.yaml")
    p_eval.add_argument("--phase", required=True, choices=["validation", "holdout"])
    p_eval.add_argument("--runs", nargs="+", default=None)
    p_eval.add_argument("--protocol", default=None)

    p_pred = sub.add_parser("predict", help="Run inference on image or folder using frozen protocol")
    p_pred.add_argument("--config", default="configs/project.yaml")
    p_pred.add_argument("--protocol", required=True)
    p_pred.add_argument("--input", required=True)
    p_pred.add_argument("--output", required=True)
    p_pred.add_argument("--mode", default="recommended", choices=["recommended", "full_image", "tiled"])

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root_dir = Path(".").resolve()
    config = load_config(root_dir / args.config)

    if args.command == "audit":
        res = run_audit(config, root_dir)
        print(json.dumps({"status": "ok", "splits": res["splits"], "issues_count_by_type": res["issues_count_by_type"]}, indent=2))
        return 0

    if args.command == "prepare":
        res = run_prepare(config, root_dir)
        print(json.dumps({"status": "ok", "splits_csv_sha256": res["splits_csv_sha256"], "reconciliation": res["reconciliation"]}, indent=2))
        return 0

    if args.command == "selftest":
        res = run_selftest(config, root_dir)
        print(json.dumps({"status": "ok", "selftest": res}, indent=2))
        return 0

    if args.command == "train":
        res = run_train(
            config=config,
            root_dir=root_dir,
            experiment=args.experiment,
            run_id=args.run_id,
            smoke_test=bool(args.smoke_test),
            resume=bool(args.resume),
        )
        print(json.dumps({"status": "ok", "run_summary": res}, indent=2))
        return 0

    if args.command == "evaluate":
        proto_p = Path(args.protocol) if args.protocol else None
        res = run_evaluate(
            config=config,
            root_dir=root_dir,
            phase=args.phase,
            runs=args.runs,
            protocol_path=proto_p,
        )
        print(json.dumps({"status": "ok", "phase": args.phase}, indent=2))
        return 0

    if args.command == "predict":
        res = run_predict(
            config=config,
            root_dir=root_dir,
            protocol_path=Path(args.protocol),
            input_path=Path(args.input),
            output_dir=Path(args.output),
            mode=args.mode,
        )
        print(json.dumps({"status": "ok", "predict_summary": res}, indent=2))
        if res["succeeded"] == 0 and res["failed"] > 0:
            return 2
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
