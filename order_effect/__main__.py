"""Command line: python -m order_effect <command> [options]. Returns nonzero on failure."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import PROFILES, REAL_PROFILES, ConfigError, load_config


def _root(value: str) -> Path:
    path = Path(value).expanduser()
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"{path} exists and is not a directory")
    return path


def _existing_file(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"{path} does not exist")
    return path


def _zip_path(value: str) -> Path:
    if not value.endswith(".zip"):
        raise argparse.ArgumentTypeError("must end in .zip")
    return Path(value).expanduser()


def _plan(args, resolve_precision: bool = False):
    from .experiment import build_plan, prepare

    cfg = load_config(args.profile, args.config, args.shots)
    data, pins = prepare(args.root, cfg, resolve_precision)
    groups = build_plan(args.root, cfg, data, pins)
    if getattr(args, "sync", None):
        args.sync.pull_shards([g.folder.name for g in groups])
    return cfg, data, pins, groups


def cmd_run(args) -> int:
    from .analysis import analyze_run
    from .experiment import log, run_inference

    cfg = load_config(args.profile, args.config, args.shots)
    if args.profile in REAL_PROFILES and not args.allow_cpu:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("No CUDA GPU detected. Real profiles need a GPU (Colab: Runtime > Change runtime "
                             "type > GPU). Use --allow-cpu only for debugging.")
    cfg, data, pins, groups = _plan(args, resolve_precision=args.profile in REAL_PROFILES)
    log(data.summary())
    log(f"profile {cfg['profile']}: {len(groups)} group(s) x 24 orders x ({len(groups[0].queries)} queries + 1 "
        f"calibration); precision {groups[0].precision}")
    sync = getattr(args, "sync", None)
    run_inference(args.root, cfg, groups,
                  after_shard=(lambda: sync.push(f"{cfg['profile']}: scored shards")) if sync else None)
    outdir = analyze_run(args.root, cfg, data, groups, pins)
    log(f"analysis written to {outdir}")
    if cfg["synthetic"]:
        log("NOTE: fixture outputs are SYNTHETIC and verify plumbing only.")
    elif cfg["profile"] == "pilot":
        log("NOTE: pilot outputs are DEVELOPMENTAL. Switch PROFILE to 'core' for the main study.")
    return 0


def cmd_status(args) -> int:
    from .experiment import status_report

    report = status_report(args.root, load_config(args.profile, args.config, args.shots), getattr(args, "sync", None))
    if args.json:
        print(json.dumps(report, indent=1))
        return 0
    print(f"profile {report['profile']}: {report['complete_shards']}/{report['expected_shards']} shards complete, "
          f"{report['scores']}/{report['expected_scores']} scores. {report['note']}")
    for g in report["groups"]:
        print(f"  {g['model']} seed {g['demo_seed']}: {g['complete']}/{g['expected']} "
              f"[{g['fingerprint']}]" + (f" INVALID: {g['invalid']}" if g["invalid"] else ""))
    if "eta" in report:
        e = report["eta"]
        print(f"  ETA for {e['remaining_shards']} shards: {e['median']} (10th-90th pct {e['low']} to {e['high']},"
              f" from {e['based_on_shards']} timed shards)")
    return 0


def cmd_analyze(args) -> int:
    from .analysis import analyze_run

    cfg, data, pins, groups = _plan(args)
    print(f"analysis written to {analyze_run(args.root, cfg, data, groups, pins)}")
    return 0


def cmd_export(args) -> int:
    from .analysis import analysis_fingerprint, scope_for
    from .config import analysis_settings
    from .export import export_final

    cfg, data, pins, groups = _plan(args)
    scope = scope_for(cfg["profile"], cfg.get("task"), cfg["shots"])
    afp = analysis_fingerprint([g.describe() for g in groups], analysis_settings(cfg))
    folder = Path(args.root) / "analysis" / f"{scope['prefix']}{cfg['profile']}-{afp[:12]}"
    if not (folder / "completeness.json").exists():
        raise SystemExit(f"no completed analysis matching the current run at {folder}; run 'analyze' first")
    archive = export_final(folder, Path(args.root) / "exports")
    print(f"exported {folder.name}\n  folder: {archive.parent / folder.name}\n  archive: {archive}")
    return 0


def cmd_replay(args) -> int:
    from .export import replay

    out = replay(args.bundle, args.output)
    print(f"replayed tables and figures written to {out}")
    return 0


def cmd_synthesize(args) -> int:
    from .synthesis import write_synthesis

    out = args.output or Path(args.root) / "synthesis"
    tables = write_synthesis(args.root, out)
    print(f"{len(tables['cells'])} cells from {len(tables['groups'])} model x set groups written to {out}")
    print(tables["tests"].to_string(index=False))
    return 0


def cmd_package(args) -> int:
    from .export import package_source

    print(f"source archive: {package_source(args.output)}")
    return 0


def cmd_preview(args) -> int:
    """Split counts, demonstrations, one development prompt and label token IDs."""
    from .experiment import prepare
    from .prompts import continuation_ids, demos_in_order, encode, prompt_format, render

    cfg = load_config(args.profile, args.config, args.shots)
    data, pins = prepare(args.root, cfg)
    print(data.summary())
    demo_set = data.demo_set(0)
    for letter, d in demo_set["demos"].items():
        print(f"demo {letter} ({cfg['labels'][d['label']].strip()}, {d['id']}): {d['text'][:100]}")
    qid, text = data.queries("development")[0]
    prompt = render(demos_in_order(demo_set, "ABCD"), text, **prompt_format(cfg))
    print(f"\n--- development prompt (order ABCD, {qid}) ---\n{prompt}\n--- end ---")
    if args.tokenizer and not cfg["synthetic"]:
        from transformers import AutoTokenizer

        for model in cfg["models"]:
            tok = AutoTokenizer.from_pretrained(model, revision=pins["models"][model], trust_remote_code=False)
            ids = encode(tok, prompt)
            conts = [continuation_ids(tok, prompt, label, ids) for label in cfg["labels"]]
            print(f"{model}: prompt {len(ids)} tokens, last 5 {ids[-5:]}, label continuations "
                  f"{dict(zip(cfg['labels'], conts))}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m order_effect", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def with_profile(sp):
        sp.add_argument("--profile", required=True, choices=PROFILES)
        sp.add_argument("--root", required=True, type=_root, help="persistent state folder")
        sp.add_argument("--config", type=_existing_file, default=None, help="alternative study.json")
        sp.add_argument("--shots", type=int, choices=(4, 8, 16), default=None, help="examples per prompt (default 4)")
        sp.add_argument("--hub-repo", default=None, help="mirror --root to this private HF dataset repo "
                        "('auto' = <user>/order-effect-runs); token from HF_TOKEN")
        return sp

    r = with_profile(sub.add_parser("run", help="prepare, resume, infer, validate and analyze"))
    r.add_argument("--allow-cpu", action="store_true", help="permit a real profile without a GPU (debug only)")
    r.set_defaults(func=cmd_run)
    s = with_profile(sub.add_parser("status", help="completed/expected shards with ETA"))
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_status)
    with_profile(sub.add_parser("analyze", help="analyze complete validated shards")).set_defaults(func=cmd_analyze)
    with_profile(sub.add_parser("export", help="export a final core/full analysis")).set_defaults(func=cmd_export)
    pv = with_profile(sub.add_parser("preview", help="data summary and a development prompt"))
    pv.add_argument("--tokenizer", action="store_true", help="also show label token IDs (downloads tokenizer)")
    pv.set_defaults(func=cmd_preview)
    sy = sub.add_parser("synthesize", help="cross-run analysis from all final replay bundles (CPU)")
    sy.add_argument("--root", required=True, type=_root)
    sy.add_argument("--output", type=Path, default=None, help="default ROOT/synthesis")
    sy.set_defaults(func=cmd_synthesize)
    rp = sub.add_parser("replay", help="regenerate tables and figures from replay.zip on CPU")
    rp.add_argument("--bundle", required=True, type=_existing_file)
    rp.add_argument("--output", required=True, type=_root)
    rp.set_defaults(func=cmd_replay)
    pk = sub.add_parser("package-source", help="zip the allowlisted source files")
    pk.add_argument("--output", required=True, type=_zip_path)
    pk.set_defaults(func=cmd_package)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .cache import IncompleteRunError
    from .data import InsufficientDataError

    try:
        args.sync = None
        if getattr(args, "hub_repo", None):
            from .hub import HubSync, default_repo

            args.sync = HubSync(default_repo() if args.hub_repo == "auto" else args.hub_repo, args.root)
            args.sync.pull()
        code = args.func(args)
        if args.sync is not None and code == 0 and args.command != "status":
            args.sync.push(f"{args.command} --profile {args.profile}", force=True)
        return code
    except (ConfigError, IncompleteRunError, InsufficientDataError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
