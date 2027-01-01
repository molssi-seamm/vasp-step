# -*- coding: utf-8 -*-

"""How VASP is launched on the cores it is given, and whether it finished.

VASP runs here as MPI processes, one per core, so each must be single-threaded. The
environment may say otherwise: an iteration of a parallel Loop sets OMP_NUM_THREADS to
all of its cores for the codes it runs, and each of 16 processes then started 16 threads
on one core, which either crashed VASP or all but stopped it.
"""

from pathlib import Path
import re
import signal

#: The environment for VASP. A command in vasp.ini can still set its own, e.g.
#: ``code = export OMP_NUM_THREADS=2 && mpiexec ...`` for a build that uses threads.
ENVIRONMENT = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

#: VASP ends OUTCAR with this section when it finishes, whatever the result.
FINISHED_TEXT = "General timing and accounting"

# What MPI launchers write around the output of VASP
_LAUNCHER = re.compile(
    r"MPI startup\(\)|^=+$|^=\s+(BAD TERMINATION|RANK \d+|KILLED BY|EXIT )"
)
# Intel MPI/MPICH, and OpenMPI
_SIGNAL = re.compile(r"(?:KILLED BY SIGNAL:|exited on signal)\s+(\d+)")


def finished(directory):
    """Whether VASP ran to its end in the directory."""
    path = Path(directory) / "OUTCAR"
    return path.exists() and FINISHED_TEXT in path.read_text(errors="replace")


def _cause(returncode, output, stderr):
    """What stopped VASP, in a few words, or None if that is not clear."""
    signals = {int(n) for n in _SIGNAL.findall(output + "\n" + stderr)}
    if "SIGSEGV" in stderr or "SIGSEGV" in output:
        signals.add(int(signal.SIGSEGV))
    if returncode is not None:
        # As subprocess gives it, and as a shell does
        if returncode < 0:
            signals.add(-returncode)
        elif 128 < returncode < 160:
            signals.add(returncode - 128)

    # When one process dies the launcher kills the others, so "killed" is the cause
    # only if there is nothing else.
    others = signals - {int(signal.SIGKILL), int(signal.SIGTERM)}
    if int(signal.SIGSEGV) in others:
        return "it crashed with a segmentation fault"
    if others:
        number = min(others)
        try:
            name = signal.Signals(number).name
        except ValueError:
            name = "unknown"
        return f"it was stopped by signal {number} ({name})"
    if int(signal.SIGKILL) in signals:
        return "it was killed (signal 9), perhaps because it ran out of memory"
    if int(signal.SIGTERM) in signals:
        return "it was told to stop (signal 15), perhaps because it ran out of time"
    return None


def _last_lines(text, n):
    lines = [line.rstrip() for line in text.splitlines()]
    lines = [line for line in lines if line.strip() and not _LAUNCHER.search(line)]
    return lines[-n:]


def failure_message(directory, result, n_lines=15):
    """Describe why VASP did not finish.

    Parameters
    ----------
    directory : str or Path
        Where VASP ran.
    result : dict or None
        What the executor returned.
    n_lines : int = 15
        How many lines to show of the end of VASP's output.

    Returns
    -------
    str
        The first line says what happened; the last lines of the output follow.
    """
    directory = Path(directory)
    result = result or {}
    returncode = result.get("returncode")
    stderr = result.get("stderr") or ""
    path = directory / "output.txt"
    output = path.read_text(errors="replace") if path.exists() else ""

    text = "VASP failed"
    cause = _cause(returncode, output, stderr)
    if cause is not None:
        text += f": {cause}"
    if returncode is None:
        text += "."
    elif returncode == 0:
        text += ". It stopped before the end of the calculation, without an error code."
    else:
        text += f" (exit status {returncode})."

    for title, lines in (
        (f"The end of its output, {path}:", _last_lines(output, n_lines)),
        ("The error output:", _last_lines(stderr, 5)),
    ):
        if lines:
            text += f"\n\n{title}\n" + "\n".join("    " + line for line in lines)
    return text
