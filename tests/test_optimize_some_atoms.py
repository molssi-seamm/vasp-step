# -*- coding: utf-8 -*-

"""Optimizing only some of the atoms, with the others and the cell fixed.

VASP's output is made up here: vaspout.h5 with the few arrays the step reads, in VASP's
atom order.
"""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import seamm
import vasp_step
from vasp_step import inputs

from . import input_harness as harness


@pytest.fixture
def db():
    from molsystem import SystemDB

    db = SystemDB(filename="file:vasp_some_atoms?mode=memory&cache=shared")
    yield db
    db.close()


def acid(db, group="P 1"):
    """O, H, C, H in SEAMM's order, which is not VASP's, with atoms outside the cell."""
    system = db.create_system(name="test")
    configuration = system.create_configuration(periodicity=3, name="start")
    configuration.cell.parameters = [6.123456789, 7.0, 8.0, 90.0, 101.23456789, 90.0]
    configuration.coordinate_system = "fractional"
    if group != "P 1":
        configuration.symmetry.group = group
    configuration.atoms.append(
        x=[-0.1234567891, -0.05, 0.3333333333, 1.02],
        y=[0.2, 0.25, 0.4, 0.4567891234],
        z=[0.1, 0.02, 0.3, 0.35],
        symbol=["O", "H", "C", "H"],
    )
    return system, configuration


def optimization(system, configuration, atoms, **values):
    node = vasp_step.Optimization()
    values = {"atoms to optimize": atoms, "k-grid method": "𝚪-point", **values}
    for key, value in values.items():
        node.parameters[key].value = value
    node._id = (1, 1)
    node._timing_data = None
    node.get_system_configuration = lambda *a, **k: (system, configuration)
    node.parent = SimpleNamespace(
        potential_metadata=harness.potential_metadata(), get_value=lambda v: v
    )
    return node, node.parameters.current_values_to_dict(context={})


def positions(poscar):
    lines = poscar.splitlines()
    assert lines[7] == "Selective dynamics" and lines[8] == "Direct"
    return [line.split() for line in lines[9:]]


@pytest.mark.parametrize(
    "selection, expected",
    [
        ("all", None),
        ("hydrogens", [0, 1, 1, 0]),
        ("all but hydrogens", [1, 0, 0, 1]),
        ("1-2, 4", [1, 1, 0, 1]),
        ("3", [0, 0, 1, 0]),
        (3, [0, 0, 1, 0]),
        ([1, 4], [1, 0, 0, 1]),
        ("[1, 4]", [1, 0, 0, 1]),
        ("1-4", None),
    ],
)
def test_selection(selection, expected):
    free = inputs.atoms_to_optimize(selection, [8, 1, 1, 6])
    assert free == (None if expected is None else [bool(i) for i in expected])


@pytest.mark.parametrize(
    "selection, message",
    [
        ("0-2", "numbered from 1 to 4"),
        ("3-5", "numbered from 1 to 4"),
        ("4-2", "numbered from 1 to 4"),
        ("oxygens", "not understood"),
        ("1-", "not understood"),
        ("-1", "not understood"),
        ("", "no atoms to optimize"),
    ],
)
def test_bad_selection(selection, message):
    with pytest.raises(ValueError, match=message):
        inputs.atoms_to_optimize(selection, [8, 1, 1, 6])


def test_no_hydrogens():
    with pytest.raises(ValueError, match="no atoms to optimize"):
        inputs.atoms_to_optimize("hydrogens", [8, 6])


def test_poscar(db):
    system, configuration = acid(db)
    node, P = optimization(system, configuration, "hydrogens")
    rows = positions(node.get_POSCAR(P))
    # O, C, H, H, with enough digits that the fixed atoms are not rounded
    assert [row[3:] for row in rows] == [["F"] * 3] * 2 + [["T"] * 3] * 2
    assert rows[0][0] == "-0.1234567891"
    assert [row[0] for row in rows[2:]] == ["-0.0500000000", "1.0200000000"]

    node, P = optimization(system, configuration, "1, 4")
    flags = [row[3] for row in positions(node.get_POSCAR(P))]
    assert flags == ["T", "F", "F", "T"]


def test_all_atoms_changes_nothing(db):
    system, configuration = acid(db)
    node, P = optimization(system, configuration, "all")
    text = node.get_POSCAR(P)
    assert "Selective" not in text and "T" not in text.split("Direct")[1]


@pytest.mark.parametrize("key", ["optimize cell shape", "optimize cell volume"])
def test_the_cell_must_be_fixed(db, key):
    system, configuration = acid(db)
    node, P = optimization(system, configuration, "hydrogens", **{key: "yes"})
    with pytest.raises(ValueError, match="along with all of the atoms"):
        node.get_POSCAR(P)


def write_output(path, configuration, order, steps, forces):
    """vaspout.h5 with these fractional coordinates (SEAMM order) wrapped into the
    cell, as VASP does."""
    n = len(steps)
    xyz = np.array(steps)[:, order, :]
    with h5py.File(path, "w") as hdf5:
        section = hdf5.create_group("intermediate/ion_dynamics")
        # Free energy, energy without entropy, and energy(sigma->0)
        section["energies"] = np.array([[-10.0, -9.8, -9.9]] * n)
        section["forces"] = np.array(forces)[:, order, :]
        section["stress"] = np.zeros((n, 3, 3))
        section["position_ions"] = xyz - np.floor(xyz)
        section["lattice_vectors"] = np.array([configuration.cell.vectors()] * n)


def analyze(node, P, start, final, tmp_path, monkeypatch, step, forces):
    x0 = start.atoms.get_coordinates(as_array=True, in_cell=False)
    wd = tmp_path / "1"
    wd.mkdir()
    node.atom_order()
    write_output(
        wd / "vaspout.h5", start, node.to_SEAMM_order, [x0, x0 + step], [forces] * 2
    )
    monkeypatch.setattr(type(node), "wd", property(lambda self: wd))
    monkeypatch.setattr(seamm, "flowchart_variables", seamm.Variables())
    node.model = P["submodel"]
    node.calculate_enthalpy_of_formation = lambda *a: ""
    saved = {}
    node.store_results = lambda configuration, data: saved.update(data)
    printed = []
    for module in (vasp_step.optimization, vasp_step.energy):
        monkeypatch.setattr(module.printer, "normal", lambda x: printed.append(str(x)))
    node.analyze(P=P, configuration=final, starting_configuration=start)
    return saved, "\n".join(printed)


@pytest.mark.parametrize("overwrite", [True, False])
def test_only_the_hydrogens_move(db, tmp_path, monkeypatch, overwrite):
    system, start = acid(db)
    final = start
    if not overwrite:
        final = system.copy_configuration(start)
    x0 = start.atoms.get_coordinates(as_array=True, in_cell=False)
    cell = start.cell.parameters
    node, P = optimization(system, start, "hydrogens")

    # The second H crosses the cell boundary at x = 1
    step = np.zeros((4, 3))
    step[1] = [0.01, 0.02, -0.03]
    step[3] = [-0.03, 0.001, 0.002]
    # Fixed atoms keep large forces
    forces = np.array([[9.0, 0, 0], [0, 0.003, 0], [0, 8.0, 0], [0, 0, 0.004]])
    results, text = analyze(node, P, start, final, tmp_path, monkeypatch, step, forces)

    x1 = final.atoms.get_coordinates(as_array=True, in_cell=False)
    assert (x1[[0, 2]] == x0[[0, 2]]).all()
    assert np.allclose(x1, x0 + step, atol=1.0e-9)
    assert final.cell.parameters == cell
    assert results["maximum atom force"] == pytest.approx(0.004)
    assert results["RMS atom force"] == pytest.approx(np.sqrt(12.5e-6))
    # The gradients of all the atoms are still there
    assert np.abs(results["gradients"]).max() == pytest.approx(9.0)
    assert "2 of 4" in text
    # The table says which atoms the forces are for
    assert "RMS force, atoms that may move" in text
    assert "Maximum force, atoms that may move" in text


def test_all_atoms_move(db, tmp_path, monkeypatch):
    """The forces are for all the atoms, and the energy is that for sigma -> 0."""
    system, start = acid(db)
    node, P = optimization(system, start, "all")
    step = np.zeros((4, 3))
    results, text = analyze(
        node, P, start, start, tmp_path, monkeypatch, step, np.ones((4, 3))
    )
    assert "Maximum force" in text and "may move" not in text
    assert results["energy"] == pytest.approx(-9.9)
    assert results["Gelec"] == pytest.approx(-10.0)


def test_a_fixed_atom_that_moved_is_an_error(db, tmp_path, monkeypatch):
    """e.g. if the order of the atoms were wrong"""
    system, start = acid(db)
    node, P = optimization(system, start, "hydrogens")
    step = np.zeros((4, 3))
    step[2, 0] = 0.001
    with pytest.raises(RuntimeError, match="Atom 3 was fixed, but VASP moved it"):
        analyze(node, P, start, start, tmp_path, monkeypatch, step, np.ones((4, 3)))


def symmetric(db):
    """P 21/c with C on an inversion center, at the origin, and O and H off it."""
    system = db.create_system(name="symmetric")
    configuration = system.create_configuration(periodicity=3, name="start")
    configuration.cell.parameters = [6.0, 7.0, 8.0, 90.0, 100.0, 90.0]
    configuration.coordinate_system = "fractional"
    configuration.symmetry.group = "P 1 21/c 1"
    configuration.atoms.append(
        x=[0.0, 0.1234567891, 0.2],
        y=[0.0, 0.0, 0.1],
        z=[0.0, 0.15, 0.2],
        symbol=["C", "O", "H"],
    )
    return system, configuration


def test_with_symmetry(db, tmp_path, monkeypatch):
    system, start = symmetric(db)
    n = start.n_atoms
    assert n == 2 + 4 + 4
    node, P = optimization(system, start, "hydrogens")
    rows = positions(node.get_POSCAR(P))
    assert [row[3] for row in rows] == ["F"] * 6 + ["T"] * 4

    asymmetric = start.atoms.get_coordinates(
        as_array=True, in_cell=False, asymmetric=True
    )
    # Move the H's as the symmetry does
    symmetry = start.symmetry
    step = np.zeros((n, 3))
    operators = [op for ops in symmetry.atom_generators for op in ops]
    moved = [0.01, -0.02, 0.03]
    for i in range(6, n):
        step[i] = symmetry.vector_x_symop(moved, operators[i], translation=False)
    # The output has rounding errors on both sides of the cell's faces
    noise = 1.0e-12 * np.array([(-1) ** i for i in range(n)])[:, None]
    analyze(node, P, start, start, tmp_path, monkeypatch, step + noise, step + 1)

    new = start.atoms.get_coordinates(as_array=True, in_cell=False, asymmetric=True)
    assert (new[:2] == asymmetric[:2]).all()
    assert np.allclose(new[2] - asymmetric[2], moved, atol=1.0e-9)


def test_equivalent_atoms_must_move_together(db):
    system, configuration = symmetric(db)
    node, P = optimization(system, configuration, "7-10")
    assert "Selective dynamics" in node.get_POSCAR(P)
    node, P = optimization(system, configuration, "7-9")
    with pytest.raises(ValueError, match="Atoms 7 and 10 are equivalent by symmetry"):
        node.get_POSCAR(P)


@pytest.mark.parametrize(
    "atoms, text",
    [
        ("hydrogens", "Only the hydrogen atoms may move"),
        ("all but hydrogens", "The hydrogen atoms are fixed"),
        ("1-3", "Only the atoms 1-3 may move"),
        ("$which", "'$which' will determine which atoms may move"),
    ],
)
def test_description(atoms, text):
    node = vasp_step.Optimization()
    node._id = (1, 1)
    node.parameters["atoms to optimize"].value = atoms
    description = " ".join(node.description_text().split())
    assert text in description
    assert "the maximum force on an atom that may move is below" in description

    node.parameters["atoms to optimize"].value = "all"
    description = " ".join(node.description_text().split())
    assert "the maximum force on an atom is below about" in description


def energy_step(system, configuration, **values):
    """An Energy step as optimization() makes, sharing its stand-ins."""
    node, _ = optimization(system, configuration, "all")
    energy = vasp_step.Energy()
    for key, value in {"k-grid method": "𝚪-point", **values}.items():
        energy.parameters[key].value = value
    energy._id = (1, 1)
    energy._timing_data = None
    energy.get_system_configuration = node.get_system_configuration
    energy.parent = node.parent
    return energy, energy.parameters.current_values_to_dict(context={})


FORCES = np.array([[1.0, 2, 3], [-4, 5, 6], [7, -8, 9], [10, 11, -12]])


@pytest.mark.parametrize("order", ["same model twice", "once"])
def test_save_gradients_stores_labels(db, tmp_path, monkeypatch, order):
    """The energy and gradients of one model, in SEAMM's order of the atoms."""
    system, start = acid(db)
    zero = np.zeros((4, 3))
    for i in range(2 if order == "same model twice" else 1):
        node, P = energy_step(system, start, **{"save gradients": "yes"})
        folder = tmp_path / str(i)
        folder.mkdir()
        analyze(node, P, start, start, folder, monkeypatch, zero, FORCES)

    model = P["submodel"]
    reference = start.properties.reference()
    assert reference["energy"] == f"E#VASP#{model}"
    assert reference["gradients"] == f"gradients#VASP#{model}"
    values = start.properties.get("*")
    assert values[f"E#VASP#{model}"]["value"] == pytest.approx(-9.9)
    assert np.allclose(values[f"gradients#VASP#{model}"]["value"], -FORCES)
    atoms = start.atoms.get_gradients(fractionals=False, as_array=True)
    assert np.allclose(atoms, -FORCES * 96.4853321, rtol=1.0e-6)

    # And in the file, if Read Structure, which this step does not need, is installed
    extxyz = pytest.importorskip("read_structure_step.formats.extxyz.extxyz")
    path = tmp_path / "labels.extxyz"
    extxyz.write_extxyz(path, [start])
    lines = path.read_text().splitlines()
    assert "REF_energy=-9.9" in lines[1] and "REF_forces" in lines[1]
    written = [[float(x) for x in line.split()[4:7]] for line in lines[2:]]
    assert np.allclose(written, FORCES)


def test_chosen_gradients_are_in_seamm_order(db, tmp_path, monkeypatch):
    """The "gradients" result, which was stored in VASP's order."""
    system, start = acid(db)
    node, P = energy_step(system, start)
    results, _ = analyze(
        node, P, start, start, tmp_path, monkeypatch, np.zeros((4, 3)), FORCES
    )
    assert np.allclose(results["gradients"], -FORCES)


@pytest.mark.parametrize(
    "spin, text",
    [
        ("none", "A non-spin-polarized calculation"),
        ("collinear", "A spin-polarized calculation"),
        ("noncollinear", "A non-collinear magnetic calculation"),
        ("$spin", "with the spin polarization given by $spin"),
    ],
)
def test_spin_description(spin, text):
    node = vasp_step.Energy()
    node._id = (1, 1)
    node.parameters["spin polarization"].value = spin
    assert text in " ".join(node.description_text().split())
