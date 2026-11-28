#!/usr/bin/env python3
"""Verify all 11 archived compact CNF + LRAT proofs (G_11 1-row + 4/4 m=6 + 6/6 m=8 Level-1 covers)
against standalone lrat-check and, if installed, the formally verified CakeML checker cake_lpr."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def main() -> None:
    bundle = Path("results/certificates/compact_lrat_proofs.tar.xz")
    assert bundle.exists(), f"Missing proof bundle: {bundle}"
    lrat_bin = shutil.which("lrat-check") or str(Path.home() / ".local/bin/lrat-check")
    cake_bin = shutil.which("cake_lpr") or (str(Path.home() / ".local/bin/cake_lpr") if (Path.home() / ".local/bin/cake_lpr").exists() else None)

    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(bundle, "r:xz") as tf:
            if sys.version_info >= (3, 12):
                tf.extractall(td, filter="data")
            else:
                tf.extractall(td)
        root = Path(td) / "compact_lrat_proofs"
        cnfs = sorted(root.glob("*.cnf"))
        assert len(cnfs) == 11, f"Expected 11 archived CNF proofs, found {len(cnfs)}"
        for cp in cnfs:
            lp = cp.with_suffix(".lrat")
            assert lp.exists(), f"Missing LRAT proof for {cp.name}"
            r1 = subprocess.run([lrat_bin, str(cp), str(lp)], capture_output=True, text=True)
            assert r1.returncode == 0 and "c VERIFIED" in r1.stdout, f"lrat-check failed on {cp.name}: {r1.stdout}"
            tag = "lrat-check OK"
            if cake_bin:
                r2 = subprocess.run([cake_bin, str(cp), str(lp)], capture_output=True, text=True)
                assert r2.returncode == 0 and "s VERIFIED UNSAT" in r2.stdout, f"cake_lpr failed on {cp.name}: {r2.stdout}"
                tag += " + cake_lpr VERIFIED UNSAT"
            print(f"  {cp.stem:28s}: {tag}")
    print("ALL 11 ARCHIVED CNF+LRAT PROOFS VERIFIED.")


if __name__ == "__main__":
    main()
