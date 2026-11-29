# ClusterUtils: Embedded Cluster Generator

A lightweight, object-oriented Python library for generating, partitioning, and analyzing embedded cluster models from crystalline unit cells. 

This tool is designed for computational materials chemistry (e.g. QM/MM methodologies). It automates the extraction of Quantum Mechanical (QM) regions according to the SKZCAM protocol, boundary (ECP) regions, and Point Charge (PC) regions.

## Features

* **Object-Oriented Architecture:** `Material`, `Cluster`, and `Atom` data structures.
* **Automated SKZCAM Generation:** Sweeps through crystal lattices to find valid QM regions according to the SKZCAM procedure.
* **Flexible Partitioning:** Slices regions according to various schemes, such as spherical radius, additive shells, or chemical bond-layer counting.
* **Boundary Math:** Uses $O(N \log N)$ KDTree spatial partitioning to determine surface coordinations.
* **Charge Scaling & Neutralization:** Automatically scales formal charges for under-coordinated boundary atoms.
* **I/O Serialization:** Native support for reading/writing formatted `.xyz` files, including visual highlighting and charge-mapping.
* Additional functionality for designing, modifying, and analyzing clusters. 

## Dependencies

This library relies on the Python standard library, but requires `scipy` for rapid spatial neighbor searches.

* Python 3.7+
* `scipy` (specifically `scipy.spatial.cKDTree`)

To install the dependency:
pip install scipy

## Quick Start

Here is a minimal example generating a QM region with 19 copper atoms and placing it within a larger cluster including ECP and PC regions.

```
from embedding import Material, Atom, make_qm_SKZCAM, partition

# 1. Define the crystal structure (Absolute Cartesian coordinates in Angstroms) for cuprous oxide
unitcell = [
        Atom('Cu', (1.06167483, 1.06167483, 3.18502449)), 
        Atom('Cu', (3.18502449, 1.06167483, 1.06167483)), 
        Atom('Cu', (1.06167483, 3.18502449, 1.06167483)), 
        Atom('Cu', (3.18502449, 3.18502449, 3.18502449)), 
        Atom('O', (2.12334966, 2.12334966, 2.12334966)), 
        Atom('O', (0.0, 0.0, 4.24669932))
    ]

cu2o = Material(
    lattice_constant=4.24669932,
    canonical_charges={'Cu': 1.0, 'O': -2.0},
    unitcell=unitcell,
    coordination={'Cu': 2, 'O': 4},
    bond_length=1.83887475, 
)

# 2. Generate a QM region centered on Oxygen with 19 Copper atoms
qm_19, qm_center = make_qm_SKZCAM(cu2o, type_target='Cu', central_atom_type='Cu', num_target=19)

# 3. Partition into QM, an ECP shell (3Å thick), and a PC field (10Å total radius)
# absolute_radii='PC' ensures the Point Charge field is cut at an exact distance
final_cluster, qm_charge = partition(
    qm_region=qm_19, 
    material=cu2o, 
    ecp_size=3.0, 
    pc_rad=10.0, 
    ecp_shape='shell',
    terminate_pc_element='Cu',
    absolute_radii='PC' 
)

# 4. Save to disk for visualization
final_cluster.to_xyz('Cu2O_Partitioned.xyz', highlight=True)
```

## Notes

* **Binary Materials Only:** Some functionality, such as automatic PC region termination logic (capping dangling bonds) and coordination boundary scaling, currently relies on a single universal bond_length defined in the Material class. It is robust only for binary materials. That is, materials with a single bond type. Purely geometric functions (get_sphere, make_supercell) remain safe for all materials.
* **Units:** All spatial measurements (lattice constants, bond lengths, radii, and coordinates) are strictly evaluated in Angstroms (Å). Charges are in elementary charge units (e).
* **Coordinate Space:** The Material.unitcell definition requires absolute Cartesian coordinates, not fractional/crystal coordinates.
* The ‘tol’ (tolerance) attribute for a Material instance is used for resolving internal geometric ambiguities. An independent ‘tol’ parameter is passed to functions concerned with macroscopic cluster construction (e.g. defining spherical boundary limits).

## References

The SKZCAM procedure for systematically selecting QM regions is introduced and validated in:

Shi, O., et al. "General embedded cluster protocol for accurate modeling of oxygen vacancies in metal-oxides." The Journal of Chemical Physics (2022).

## Acknowledgements

This library was developed while conducting research under the supervision of Profs. Robert Baker and Alexander Sokolov at The Ohio State University.

All physical models, cluster construction algorithms, and validation benchmarks were designed and verified by the author. Large language models (LLMs) were used to assist in refactoring the codebase into an object-oriented architecture and drafting Markdown documentation.
