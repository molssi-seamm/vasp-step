#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Launching VASP with one thread per process, and reporting its failures."""

from types import SimpleNamespace

import pytest

import seamm
import seamm_exec
import vasp_step
from vasp_step import energy, outcome, resolver

FINISHED = "\n General timing and accounting informations for this job:\n"
OUTPUT = """\
[0] MPI startup(): Intel(R) MPI Library, Version 2021.16
 running   16 mpi-ranks, with   16 threads/rank, on    1 nodes
 FFT: planning ... GRID
 WAVECAR not read
"""


def bad_termination(*signals):
    """What Intel MPI writes when processes are stopped by these signals."""
    names = {9: "Killed", 11: "Segmentation fault"}
    bar = "=" * 83
    return "".join(
        f"\n{bar}\n=   BAD TERMINATION OF ONE OF YOUR APPLICATION PROCESSES\n"
        f"=   RANK {i} PID {1000 + i} RUNNING AT node\n"
        f"=   KILLED BY SIGNAL: {n} ({names[n]})\n{bar}\n"
        for i, n in enumerate(signals)
    )


@pytest.mark.parametrize(
    "output, result, expected",
    [
        # One process crashed and the launcher killed the rest
        (bad_termination(9, 9, 11, 9), {"returncode": 9}, "segmentation fault"),
        # The crash is only in the error output
        (
            bad_termination(9, 9),
            {"returncode": 174, "stderr": "forrtl: severe (174): SIGSEGV, seg..."},
            "segmentation fault (exit status 174)",
        ),
        ("mpiexec noticed ... exited on signal 11 (Seg...).", {}, "segmentation"),
        ("", {"returncode": 139}, "segmentation fault (exit status 139)"),
        ("", {"returncode": -6}, "signal 6 (SIGABRT)"),
        (bad_termination(9, 9), {"returncode": 9}, "ran out of memory"),
        ("", {"returncode": 143}, "ran out of time"),
        ("", {"returncode": 1}, "VASP failed (exit status 1)."),
        ("", {"returncode": 0}, "without an error code"),
        ("", None, "VASP failed."),
    ],
)
def test_cause(tmp_path, output, result, expected):
    (tmp_path / "output.txt").write_text(OUTPUT + output)
    text = outcome.failure_message(tmp_path, result)
    assert expected in text.splitlines()[0]
    # The end of VASP's own output, without the launcher's messages
    assert "WAVECAR not read" in text
    assert "MPI startup" not in text and "BAD TERMINATION" not in text


def test_message_without_any_output(tmp_path):
    text = outcome.failure_message(
        tmp_path, {"returncode": 127, "stderr": "mpiexec: command not found\n"}
    )
    assert text.startswith("VASP failed (exit status 127).")
    assert "mpiexec: command not found" in text


def test_resolver_gives_one_thread_unless_the_task_says():
    config = {"code": "vasp_std"}
    _, _, env = resolver.resolve(config, ["{code}"], {}, {}, "/r")
    assert env == {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    _, _, env = resolver.resolve(config, ["{code}"], {"OMP_NUM_THREADS": "2"}, {}, "/r")
    assert env["OMP_NUM_THREADS"] == "2"


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run an Energy step with a shell script as VASP; returns what it did."""
    wd = tmp_path / "1"
    wd.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    # As an iteration of a parallel Loop sets it
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.setattr(seamm.Node, "run", lambda self, printer=None: "next")
    monkeypatch.setattr(seamm, "flowchart_variables", seamm.Variables())
    monkeypatch.setattr(
        seamm_exec,
        "computational_environment",
        lambda *a, **k: {"NTASKS": 2, "NNODES": 1, "MEM_PER_CPU": 10**9},
    )

    def _run(script, prefix="", **values):
        vasp = tmp_path / "vasp"
        vasp.write_text("#!/bin/bash\n" + script)
        vasp.chmod(0o755)
        (root / "vasp.ini").write_text(
            f"[local]\ninstallation = local\ncode = {prefix}{vasp}\n"
        )
        node = vasp_step.Energy()
        for key, value in values.items():
            node.parameters[key].value = value
        node._id = (1, 1)
        monkeypatch.setattr(type(node), "directory", property(lambda self: str(wd)))
        node.parent = SimpleNamespace(
            options={"ncores": "available"},
            global_options={"ncores": "available", "root": str(root)},
            flowchart=SimpleNamespace(executor=seamm_exec.Local()),
        )
        node.get_system_configuration = lambda *a, **k: (None, None)
        node._gamma_point_only = False
        node.get_input = lambda P: {"INCAR": "ENCUT = 500\n"}
        states = []
        monkeypatch.setattr(
            energy.seamm_exec,
            "record_timing",
            lambda *a, state=None, **k: states.append(state),
        )
        printed = []
        for name in ("important", "normal"):
            monkeypatch.setattr(
                energy.printer, name, lambda x: printed.append(str(x)), raising=False
            )
        analyzed = []
        node.analyze = lambda **k: analyzed.append(True)
        error = None
        try:
            assert node.run() == "next"
        except RuntimeError as e:
            error = str(e)
        return SimpleNamespace(
            wd=wd, error=error, analyzed=analyzed, states=states, text="".join(printed)
        )

    return _run


GOOD = f"""echo "threads $OMP_NUM_THREADS $MKL_NUM_THREADS"
echo "{FINISHED}" > OUTCAR
touch vaspout.h5
"""


def test_one_thread_per_process(run):
    result = run(GOOD)
    assert result.error is None
    assert (result.wd / "output.txt").read_text() == "threads 1 1\n"
    assert result.analyzed and result.states == ["finished"]
    assert (result.wd / "success.dat").exists()


def test_the_command_can_set_the_threads(run):
    result = run(GOOD, prefix="export OMP_NUM_THREADS=2 && ")
    assert (result.wd / "output.txt").read_text() == "threads 2 1\n"


def test_a_crash_is_reported_before_reading_the_results(run):
    """The crash left part of vaspout.h5, and reading it gave only an h5py error."""
    crash = "echo 'WAVECAR not read'\ntouch OUTCAR vaspout.h5\nkill -SEGV $$\n"
    result = run(crash)
    assert "segmentation fault" in result.error.splitlines()[0]
    assert "WAVECAR not read" in result.error
    assert not result.analyzed and result.states == ["failed"]
    assert not (result.wd / "success.dat").exists()


def test_stopping_early_without_an_error_code_is_a_failure(run):
    result = run("echo 'some error in the input'\ntouch OUTCAR vaspout.h5\n")
    assert "without an error code" in result.error
    assert "some error in the input" in result.error


def test_the_output_of_an_earlier_run_does_not_count(run):
    assert run(GOOD).error is None
    path = "1/success.dat"
    (run(GOOD).wd.parent / path).unlink()
    result = run("exit 3\n")
    assert result.error.startswith("VASP failed (exit status 3).")


def test_an_error_code_after_finishing_is_a_warning(run):
    result = run(GOOD + "exit 5\n")
    assert result.error is None and result.analyzed
    assert "exit status 5" in " ".join(result.text.split())


def test_a_finished_run_is_not_rerun_but_is_analyzed(run):
    """It stopped with an error about 'input_only' instead."""
    run(GOOD)
    result = run("exit 3\n")
    assert result.error is None and result.analyzed
