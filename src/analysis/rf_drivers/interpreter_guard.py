"""Check that the imported ``analysis`` package belongs to this checkout.

The conda environment carries an editable install that resolves ``analysis`` to
the main working tree even when Python is started from another worktree, unless
``PYTHONPATH`` names that worktree's ``src``. Running this package against
another checkout's ``analysis.pipeline`` would validate files against the wrong
constants, so every entry point calls :func:`require_own_checkout` first.

This is a check, not an environment switch: it never edits ``sys.path``.
"""

from __future__ import annotations

from pathlib import Path

#: Repository root of the checkout this file lives in
#: (``src/analysis/rf_drivers/`` -> root).
REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def require_package_under(package_file: str, repo_root: Path) -> None:
    """Raise unless *package_file* lies inside ``repo_root / 'src'``."""
    resolved = Path(package_file).resolve()
    src_root = (Path(repo_root) / "src").resolve()
    if src_root not in resolved.parents:
        raise ValueError(
            f"'analysis' was imported from {resolved}, which is outside {src_root}. "
            f"Set PYTHONPATH to {src_root} before starting Python: the conda "
            f"environment resolves 'analysis' to another checkout otherwise."
        )


def require_own_checkout() -> None:
    """Raise unless ``analysis`` and ``analysis.pipeline`` come from this checkout."""
    import analysis
    import analysis.pipeline.shared_constants as shared_constants

    require_package_under(analysis.__file__, REPO_ROOT)
    require_package_under(shared_constants.__file__, REPO_ROOT)
