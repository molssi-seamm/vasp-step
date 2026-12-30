# -*- coding: utf-8 -*-

"""The Optimization dialog offers the choice of atoms only when it can be used. Skipped
when no display is available."""

import json

import pytest

# The dialog lists the potentials of the installation, which a test machine lacks
POTENTIALS = {
    f"potpaw_{functional}.{version}": {
        element: {"element": element, "Emax": "400.0"} for element in ("H", "O")
    }
    for functional in ("PBE", "LDA")
    for version in ("54", "64")
}


@pytest.fixture()
def root():
    import tkinter as tk

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available for Tk")
    root.withdraw()
    import Pmw

    Pmw.initialise(root)
    yield root
    root.destroy()


@pytest.fixture()
def dialog(root, tmp_path, monkeypatch):
    import seamm

    (tmp_path / "index.json").write_text(json.dumps(POTENTIALS))
    monkeypatch.setattr(
        "vasp_step.tk_energy.installation_path", lambda *parts: tmp_path
    )

    flowchart = seamm.Flowchart(namespace="org.molssi.seamm", directory=".")
    vasp = flowchart.create_node("VASP")
    flowchart.add_node(vasp)
    tk_subflowchart = seamm.TkFlowchart(
        master=root,
        flowchart=vasp.subflowchart,
        namespace="org.molssi.seamm.vasp.tk",
    )
    node = vasp.subflowchart.create_node("Optimization")
    vasp.subflowchart.add_node(node)
    tk_node = tk_subflowchart.plugin_manager.get("Optimization").create_tk_node(
        tk_flowchart=tk_subflowchart,
        node=node,
        canvas=tk_subflowchart.canvas,
        x=100,
        y=100,
    )
    tk_node.create_dialog()
    return tk_node


def shown(dialog):
    dialog.reset_calculation_frame()
    return dialog["atoms to optimize"].winfo_manager() == "grid"


def test_the_choice_of_atoms(dialog):
    assert shown(dialog)
    dialog["atoms to optimize"].set("1-4, 8")
    assert shown(dialog)
    assert dialog["atoms to optimize"].get() == "1-4, 8"


@pytest.mark.parametrize(
    "key, value",
    [
        ("optimize cell shape", "yes"),
        ("optimize cell volume", "yes"),
        ("optimize atom positions", "no"),
    ],
)
def test_all_atoms_when_there_is_no_choice(dialog, key, value):
    """A hidden choice must not stop the job when it runs."""
    dialog["atoms to optimize"].set("hydrogens")
    dialog[key].set(value)
    assert not shown(dialog)
    assert dialog["atoms to optimize"].get() == "all"
