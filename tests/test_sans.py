"""Exercise the same SANS entry point and exported scripts as the worker image."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from deepagents.backends.protocol import ExecuteResponse
from scipy.special import spherical_jn

from juena.tools import sans
from juena.tools.analysis.sans import execute_request


def curve(path, amplitude=50, radius=30, sigma=0.1):
    q = np.linspace(0.003, 0.035, 50)
    y = amplitude * np.exp(-np.square(q * radius) / 3) + 0.2
    np.savetxt(
        path, np.column_stack([q, y, np.full_like(q, sigma)]), header="q,I,sigma", comments="", delimiter=","
    )
    return str(path)


def guinier(paths, shared=False):
    count = len(paths) if shared else 1
    return {
        "operation": "fit",
        "model": "guinier",
        "paths": paths,
        "shared_rg": shared,
        "start": [40] * count + [25],
        "lower": [0] * count + [5],
        "upper": [150] * count + [60],
    }


def test_batch_independent_fits_and_standalone_replay(tmp_path, capsys):
    inputs = [curve(tmp_path / "a.csv"), curve(tmp_path / "b.csv", 40, 19)]
    execute_request(guinier(inputs), tmp_path)
    reports = json.loads(capsys.readouterr().out)
    assert len({p for r in reports for p in r["outputs"]}) == 6
    for report, path, radius in zip(reports, inputs, [30, 19], strict=True):
        assert report["extra"]["inputs"] == [path]
        assert report["values"]["Rg"] == pytest.approx(radius)
        assert report["unscaled_errors"]["Rg"] > 0
        assert report["reduced_chi2"] < 1e-14
        script, result, image = map(Path, report["outputs"])
        assert image.name.startswith(f"fit-{Path(path).stem}-")
        assert image.read_bytes().startswith(b"\x89PNG")
        assert json.loads(result.read_text())["parameter_covariance"] is not None
    replay = tmp_path / "replay"
    replay.mkdir()
    shutil.move(inputs[1], replay / "b.csv")
    subprocess.run([sys.executable, str(script)], cwd=replay, check=True)
    assert json.loads((replay / "fit.json").read_text())["values"] == reports[1]["values"]


def test_joint_fit_has_one_shared_radius_and_absolute_errors(tmp_path, capsys):
    paths = [curve(tmp_path / "a.csv"), curve(tmp_path / "b.csv", 37)]
    execute_request(guinier(paths, shared=True), tmp_path)
    [report] = json.loads(capsys.readouterr().out)
    assert report["values"] == pytest.approx({"I0_1": 50, "I0_2": 37, "Rg": 30})
    assert report["n"] == 100 and report["dof_nominal"] == 97
    assert len(report["outputs"]) == 3
    assert Path(report["outputs"][0]).name.startswith("fit-a-b-")
    q = np.linspace(0.003, 0.035, 50)
    g = np.exp(-((q * 30) ** 2) / 3)
    jac = np.column_stack([np.r_[g, 0 * g], np.r_[0 * g, g], -20 * np.r_[50 * g * q**2, 37 * g * q**2]]) / 0.1
    expected = np.sqrt(np.diag(np.linalg.inv(jac.T @ jac)))
    np.testing.assert_allclose(list(report["unscaled_errors"].values()), expected, rtol=1e-6)


def test_sphere_matches_independent_spherical_bessel_calculation(tmp_path, capsys):
    path = tmp_path / "s.csv"
    q = np.linspace(0.002, 0.25, 100)
    z = np.arange(-20, 21) / 5
    radii = 48 * (1 + 0.115 * z)
    qr = np.outer(q, radii)
    y = 0.03 + 85 * np.average(
        (3 * spherical_jn(1, qr) / qr) ** 2, weights=np.exp(-z * z / 2) * radii**6, axis=1
    )
    np.savetxt(path, np.column_stack([q, y, 0.01 * y]), header="q,I,sigma", comments="", delimiter=",")
    execute_request(
        {
            "operation": "fit",
            "model": "sphere",
            "paths": [str(path)],
            "shared_rg": False,
            "start": [70, 45, 0.08, 0.04],
            "lower": [0, 20, 0.01, 0],
            "upper": [200, 80, 0.2, 1],
        },
        tmp_path,
    )
    [report] = json.loads(capsys.readouterr().out)
    assert report["values"] == pytest.approx({"I0": 85, "R": 48, "cv": 0.115, "B": 0.03})


def test_active_bound_suppresses_errors(tmp_path, capsys):
    execute_request(guinier([curve(tmp_path / "bound.csv", radius=70)]), tmp_path)
    [report] = json.loads(capsys.readouterr().out)
    assert report["active_bounds"] == ["Rg"]
    assert report["unscaled_errors"] is None and report["warning"]


def test_inspect_plot_and_invalid_batch_do_not_publish_partial_fits(tmp_path, capsys):
    good, bad = curve(tmp_path / "a.csv"), curve(tmp_path / "b.csv", sigma=0)
    execute_request({"operation": "inspect", "paths": [bad]}, tmp_path)
    assert json.loads(capsys.readouterr().out)["nonpositive_sigma"] == 50
    with pytest.raises(subprocess.CalledProcessError):
        execute_request(guinier([good, bad]), tmp_path)
    assert not list(tmp_path.glob("fit*"))
    execute_request({"operation": "plot", "paths": [good]}, tmp_path)
    assert Path(json.loads(capsys.readouterr().out)["plot"]).is_file()


@pytest.mark.asyncio
async def test_sandbox_validation_and_missing_execution_evidence(monkeypatch):
    runtime = SimpleNamespace(context={"run_id": "run"}, tool_call_id="test")
    path = "/workspace/uploads/curve.csv"
    monkeypatch.setattr(sans, "sandbox_enabled", lambda: False)
    assert (await sans.inspect_data.coroutine(path, runtime)).status == "error"
    monkeypatch.setattr(sans, "sandbox_enabled", lambda: True)
    for invalid in ["/etc/foo.csv", "/workspace/../x.csv", "/workspace/uploads/a.py"]:
        assert (await sans.plot_data.coroutine(invalid, runtime)).status == "error"
    with pytest.raises(RuntimeError, match="run_id"):
        await sans.inspect_data.coroutine(path, SimpleNamespace(context={}))

    class Backend:
        async def aexecute(self, command):
            return ExecuteResponse(output="success", exit_code=0)

    monkeypatch.setattr(sans, "runtime_sandbox_backend", Backend)
    result = await sans.inspect_data.coroutine(path, runtime)
    assert result.update["messages"][0].status == "error"
    assert result.update["execution_events"][0]["status"] == "tool_error"
