"""Portable environment-variable and CLI path resolution for pereira/audit_v2 scripts."""
import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_dir(cli_val: str | None = None) -> Path:
    val = cli_val or os.environ.get("PEREIRA_DATA_DIR")
    if val:
        return Path(val)
    return REPO_ROOT / "data"


def resolve_feat_dir(cli_val: str | None = None) -> Path:
    val = cli_val or os.environ.get("PEREIRA_FEAT_DIR")
    if val:
        return Path(val)
    return REPO_ROOT / "out"


def resolve_audit_out_dir(cli_val: str | None = None) -> Path:
    val = cli_val or os.environ.get("PEREIRA_AUDIT_OUT_DIR")
    if val:
        return Path(val)
    return REPO_ROOT / "out_audit"


def resolve_hf_home(cli_val: str | None = None) -> Path:
    val = cli_val or os.environ.get("HF_HOME")
    if val:
        return Path(val)
    return Path.home() / ".cache" / "huggingface"


def add_path_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--data-dir", default=None, help="Directory containing assy_*.nc and ceiling_*.nc (env: PEREIRA_DATA_DIR)")
    parser.add_argument("--features-dir", default=None, help="Directory containing cached isolated-sentence features (env: PEREIRA_FEAT_DIR)")
    parser.add_argument("--out-dir", default=None, help="Directory for audit outputs/exports (env: PEREIRA_AUDIT_OUT_DIR)")
    parser.add_argument("--hf-home", default=None, help="Offline Hugging Face cache directory (env: HF_HOME)")
    return parser


def apply_path_env(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Resolve paths from CLI flags / env vars and propagate env vars to child workers."""
    data_dir = resolve_data_dir(getattr(args, "data_dir", None))
    feat_dir = resolve_feat_dir(getattr(args, "features_dir", None))
    out_dir = resolve_audit_out_dir(getattr(args, "out_dir", None))
    hf_home = resolve_hf_home(getattr(args, "hf_home", None))
    os.environ["PEREIRA_DATA_DIR"] = str(data_dir)
    os.environ["PEREIRA_FEAT_DIR"] = str(feat_dir)
    os.environ["PEREIRA_AUDIT_OUT_DIR"] = str(out_dir)
    os.environ["HF_HOME"] = str(hf_home)
    return data_dir, feat_dir, out_dir, hf_home
