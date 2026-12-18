"""Run fixed SANS operations inside the scientific sandbox."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4


def _fit(work, spec):
    """Run exactly the script the scientist will receive, in its own directory."""
    work.mkdir()
    script = work / "fit.py"
    source = Path(__file__).with_name("fitting.py").read_text(encoding="utf-8")
    script.write_text(source + f"\nfit_curves(**{spec!r})\n", encoding="utf-8")
    subprocess.run(
        [sys.executable, str(script)],
        cwd=work,
        check=True,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    report = json.loads((work / "fit.json").read_text())
    # Keep the covariance and residual locations in the download.
    report.pop("parameter_covariance")
    report["marginal_z"].pop("first_10_abs_gt_2")
    return report


def _stem(paths):
    """Name the outputs after their data, so two plots side by side say which file each shows."""
    names = "-".join(re.sub(r"[^A-Za-z0-9_.]+", "_", Path(p).stem) for p in paths)
    return f"fit-{names[:40]}-{uuid4().hex[:12]}"


def _fit_batch(paths, shared_rg, output, settings):
    groups = [paths] if shared_rg else [[p] for p in paths]
    with tempfile.TemporaryDirectory() as tmp:
        jobs = {Path(tmp) / str(i): dict(settings, paths=group) for i, group in enumerate(groups)}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(_fit, work, spec) for work, spec in jobs.items()]
            reports = [f.result() for f in futures]
        # A failed sibling cannot leave a partial batch in the output directory.
        for (work, spec), report in zip(jobs.items(), reports, strict=True):
            stem = _stem(spec["paths"])
            report["outputs"] = []
            for ext in (".py", ".json", ".png"):
                target = output / (stem + ext)
                shutil.copyfile(work / ("fit" + ext), target)
                report["outputs"].append(str(target))
        return reports


def execute_request(request, output=Path("/workspace/outputs")):
    operation = request["operation"]
    paths = request["paths"]
    if not 1 <= len(paths) <= 3 or len(set(paths)) != len(paths):
        raise ValueError("Supply one to three distinct CSV inputs")
    for path in paths:
        if not Path(path).is_file():
            raise ValueError(f"Missing staged input: {path}")
    if operation == "fit":
        settings = {key: request[key] for key in ("model", "start", "lower", "upper")}
        result = _fit_batch(paths, request["shared_rg"], output, settings)
    elif operation in ("inspect", "plot") and len(paths) == 1:
        import numpy as np

        from .fitting import columns

        q, intensity, sigma = columns(paths[0], "q", "I", "sigma")
        result = {
            "input": paths[0],
            "rows": len(q),
            "columns": ["q", "I", "sigma"],
            "q_range": [float(q.min()), float(q.max())],
            "I_range": [float(intensity.min()), float(intensity.max())],
            "sigma_range": [float(sigma.min()), float(sigma.max())],
            "nonpositive_sigma": int(np.count_nonzero(sigma <= 0)),
        }
        if operation == "plot":
            from matplotlib.figure import Figure

            if result["nonpositive_sigma"]:
                raise ValueError("Standard deviations must be positive")
            fig = Figure(figsize=(7, 4), layout="constrained")
            ax = fig.subplots()
            ax.errorbar(q, intensity, yerr=sigma, fmt=".", capsize=2)
            ax.set(xlabel="q (1/Å)", ylabel="I (1/cm)", title=Path(paths[0]).name)
            path = output / f"curve-{uuid4().hex[:12]}.png"
            fig.savefig(path)
            result["plot"] = str(path)
    else:
        raise ValueError("Unknown operation or wrong number of inputs")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    execute_request(json.loads(sys.argv[1]))
