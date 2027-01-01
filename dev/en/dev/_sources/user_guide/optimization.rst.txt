Optimizing only some of the atoms
=================================

**Atoms to optimize** in the Optimization step chooses the atoms that may move. The
others are fixed, using VASP's selective dynamics:

- ``all``, the default;
- ``hydrogens``, for example to correct the short X-H bonds of a crystal structure from
  X-ray diffraction, leaving the other atoms where they were measured;
- ``all but hydrogens``;
- the numbers of the atoms, such as ``1-4, 8``. The atoms are numbered from 1 in the
  order they have in SEAMM, which is not the order in VASP's files. A crystal with
  symmetry has all the atoms of the cell, and atoms that are equivalent by symmetry must
  be chosen together.

The cell must be fixed: the choice is not offered when the shape or volume of the cell is
optimized, or when the atom positions are not.

The fixed atoms and the cell keep exactly the values that they had. The maximum and RMS
forces in the results are over the atoms that may move, since the fixed atoms usually
keep large forces. The gradients, if saved, are those of all the atoms.
