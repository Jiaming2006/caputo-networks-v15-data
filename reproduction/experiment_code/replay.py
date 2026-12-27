"""Verify the enclosed computation archive or replay it in a separate directory."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import json

HERE = Path(__file__).resolve().parent
REPLICATION = HERE.parent / "replication"
BUNDLE = REPLICATION / "Caputo_L1_audit"
EXPECTED = json.loads((HERE.parent/'generated_hashes.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="use the supplied solver tables and check all reported tables in a temporary directory")
    args = parser.parse_args()
    if not BUNDLE.is_dir():
        parser.error("missing replication/Caputo_L1_audit directory")
    if not args.check and not (shutil.which("g++") and shutil.which("bash")):
        parser.error("install Bash and g++ with C++17 support for the equation solves")
    # Use the active virtual environment in the nested Bash scripts too.
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env.get("PATH", "")
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("KEEP_ALL", None)
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "BLIS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
        env[name] = "1"
    for name in ("NPROC", "DISC_THREADS", "REPLAY_THREADS"):
        env.setdefault(name, "1")
    start = time.monotonic()

    def run(directory, *command):
        print(f"[{time.monotonic()-start:.1f} s] {directory.name}  {' '.join(map(str,command))}",
              flush=True)
        subprocess.run(command, cwd=directory, env=env, check=True)

    def execute(work):
        print("Copying the solver directory into", work, flush=True)
        shutil.copytree(BUNDLE,work/BUNDLE.name)
        audit = work / "Caputo_L1_audit"
        out = work / "experiment_code"
        out.mkdir()
        for script in ("extract.py", "replay_short.py", "replay_matched.py", "reproduce.py"):
            shutil.copyfile(HERE / script, out / script)
        py = sys.executable
        graphs = work / "graphs"
        shutil.copytree(HERE.parent / "graphs", graphs)
        if not args.check:
            run(graphs, py, "graph.py")
        run(graphs, py, "check.py")
        run(audit, py, "check_data.py", "--hash")
        run(audit, py, "disc/validate.py")
        if args.check:
            for name in ("short_check.csv", "matched_check.csv"):
                shutil.copyfile(HERE / name, out / name)
        else:
            run(audit, py, "-c", "import numpy, scipy, mpmath, matplotlib")
            run(audit, "bash", "run_all.sh")
            run(out, py, "replay_short.py", audit)
            run(out, py, "replay_matched.py", audit)
        run(out, py, "extract.py", audit)
        if args.check:
            shutil.copyfile(HERE / "slopes.csv", out / "slopes.csv")
        else:
            shutil.copyfile(HERE / "slopes.py", out / "slopes.py")
            run(out, py, "slopes.py")
        run(out, py, "reproduce.py")
        for name in ("continuous_rows.tex", "matched_rows.tex", "noise_rows.tex", "pair_rows.tex", "comparison_rows.tex"):
            if hashlib.sha256((out/name).read_bytes()).hexdigest() != EXPECTED["experiment_code/"+name]:
                raise RuntimeError(f"reconstructed numerical rows differ in {name}")
        for name in ("inverse", "window", "cancellation", "graphs"):
            path = work / "figures" / (name + ".pdf")
            assert path.read_bytes().startswith(b"%PDF-")
            match = hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED["figures/"+path.name]
            print(name, "byte match" if match else "PDF differs, compare TeX environment and numerical inputs")
        shutil.copyfile(HERE / "check_print.py", out / "check_print.py")
        (work / "replication").mkdir()
        shutil.copytree(BUNDLE, work / "replication" / BUNDLE.name)
        run(out, py, "check_print.py")
        print(f"All five tables reproduced in {time.monotonic()-start:.1f} s.", flush=True)

    if args.check:
        with tempfile.TemporaryDirectory() as tmp:
            execute(Path(tmp).resolve())
    else:
        dest = Path(tempfile.mkdtemp(dir=REPLICATION, prefix="rerun-")).resolve()
        execute(dest)
        print("Full outputs retained in", dest)


if __name__ == "__main__":
    main()
