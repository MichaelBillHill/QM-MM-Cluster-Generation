"""
cluster_utils.py
Uses object-oriented Atom/Cluster models and a generic Material configuration with one bond type (e.g. Cu2O).
"""

import warnings
from scipy.spatial import cKDTree
from pathlib import Path
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

# --- Core Data Structures ---

@dataclass
class Material:
    """Encapsulates material-specific properties to avoid hardcoding."""
    lattice_constant: float
    canonical_charges: Dict[str, float] # the default charges to be assigned to each atom type in the bulk
    unitcell: List['Atom']
    coordination: Dict[str, int] # the bulk coordinations of each atom type
    bond_length: float
    precision: int = 8 # coordinates will be kept to this number of decimal places
    
    # if two values are within this tolerance, they are considered equal; 
    # 1e-7 would be sufficient to account for rounding error associated with precision 1e-8, 
    # and 1e-6 allows for additional imprecision in final decimal place from other sources
    tol: float = 1e-6 

    def __post_init__(self):
        """Validates the material configuration immediately after initialization."""
        # Check if the material is ternary or higher-order
        if len(self.canonical_charges) > 2:
            warnings.warn(
                f"Material initialized with {len(self.canonical_charges)} elements. "
                "Warning: Topological functions (e.g. get_layers, fully_coordinate, adjust_charges) "
                "rely on a single universal bond_length and are currently only robust "
                "for binary materials. Purely geometric functions (e.g. get_sphere, get_shell) "
                "will still function safely.",
                UserWarning
            )

@dataclass
class Atom:
    """Fundamental object representing an individual atom in 3D space."""
    element: str
    coords: Tuple[float, float, float]
    charge: float = 0.0
    region: Optional[int] = None # 0: QM, 1: ECP, 2: PC

    def dist_2(self, other_coords: Tuple[float, float, float]) -> float:
        '''
        Return the squared distance from a reference atom.
        Using squared distance avoids the computational cost of the square root operation during sorting.
        
        Parameters:
            other_coords: A tuple of (x, y, z) coordinates to measure the distance to.
        '''
        return sum((a - b)**2 for a, b in zip(self.coords, other_coords))

class Cluster:
    """A wrapper class for a collection of Atom objects to handle bulk structural operations."""
    def __init__(self, atoms: List[Atom] = None):
        self.atoms = atoms if atoms is not None else []

    def __len__(self):
        return len(self.atoms)

    def __iter__(self):
        return iter(self.atoms)

    def append(self, atom: Atom):
        self.atoms.append(atom)

    def get_coords(self) -> List[Tuple[float, float, float]]:
        # Returns a pure coordinate list, useful for fast KDTree initialization
        return [atom.coords for atom in self.atoms]
    
    def get_elements(self) -> List[str]:
        return [atom.element for atom in self.atoms]

    def find_dimensions(self, bounds: bool=False):
        '''
        Return the length of the cluster along each axis (or the min and max coordinates along each axis if bounds is True).
        
        Parameters:
            bounds: If True, returns a list of [min_x, min_y, min_z, max_x, max_y, max_z] 
                    instead of the total lengths [len_x, len_y, len_z].
        '''
        coords = list(zip(*self.get_coords()))
        if not coords:
            return [0, 0, 0]
        
        # Determine the bounding box of the cluster
        mins = [min(axis) for axis in coords]
        maxs = [max(axis) for axis in coords]
        
        return [max_coord - min_coord for min_coord, max_coord in zip(mins, maxs)] if not bounds else mins + maxs

    def find_central_atom(self, atom_type: str=None, full_detail: bool=False, tol: float=1e-6, precision: int=8):
        """
        Finds the atom physically closest to the geometric center of the cluster's bounding box.
        
        Parameters:
            atom_type: Optional string (e.g., 'O') to restrict the search to a specific element.
            full_detail: If True, returns a tuple of (list of equidistant atoms, min_distance, geometric_center).
            tol: Distance threshold to consider multiple atoms as equidistant from the center.
            precision: Number of decimal places to round the calculated geometric center.
        """
        bounds = self.find_dimensions(bounds=True)
        # Calculate the absolute midpoint of the bounding box
        geo_center = tuple(round((bounds[i] + bounds[i+3]) / 2, precision) for i in range(3))
        
        min_dist_2 = float('inf')
        central_atoms = []
        
        for atom in self.atoms:
            # Skip if we are filtering by element and it doesn't match
            if atom_type and atom.element != atom_type:
                continue
            
            atom_dist_2 = atom.dist_2(geo_center)
            
            # If we find a strictly closer atom, reset the list
            if atom_dist_2 < min_dist_2:
                min_dist_2 = atom_dist_2
                central_atoms = [atom]
            # If an atom is equally close (within tolerance), add it to the list of ties
            elif abs(atom_dist_2 - min_dist_2) < tol:
                central_atoms.append(atom)

        if full_detail:
            return central_atoms, min_dist_2**0.5, geo_center

        # Alert the user if a geometric tie is arbitrarily broken to prevent silent physical non-determinism
        if len(central_atoms) > 1:
            warnings.warn(
                f"Multiple atoms ({len(central_atoms)}) found at the minimum distance to the geometric center. "
                "Returning the first one found. To see all equidistant atoms, pass 'full_detail=True'.", 
                UserWarning
            )
        
        return central_atoms[0] if central_atoms else None

    @classmethod
    def from_xyz(cls, xyz_file: str, precision: int = 8) -> 'Cluster':
        """
        Method to instantiate a Cluster directly from an XYZ file.
        
        Parameters:
            xyz_file: The path to the standard .xyz text file.
            precision: Decimal precision to round imported coordinates to.
        """
        # Expand user path (converts '~' to the actual home directory)
        filepath = Path(xyz_file).expanduser()
        if not filepath.exists():
            raise FileNotFoundError(f"File '{filepath}' does not exist.")
        
        atoms = []
        with open(filepath, 'r') as file:
            for line in file:
                parts = line.split()
                # Standard XYZ format: Element X Y Z. 
                # Checking for exactly 4 parts skips the atom-count header (1 part) 
                # and the title line (variable parts), purely targeting the data.
                if len(parts) == 4:
                    try:
                        # Extract and round the X, Y, Z coordinates
                        coords = tuple(round(float(c), precision) for c in parts[1:])
                        atoms.append(Atom(element=parts[0], coords=coords))
                    except ValueError:
                        # Safely skip any weirdly formatted lines that happen to have 4 words 
                        # but contain non-numeric coordinate data
                        continue
                        
        # cls(atoms) acts identically to Cluster(atoms), but also works if you subclass Cluster later.
        return cls(atoms)

    def to_xyz(self, filename: str, charges: bool = False, highlight: bool = False, 
               region_labels: Dict[int, str] = None, overwrite: bool = True, precision: int = 8):
        """
        Serializes the cluster instance to an XYZ file.
        
        Parameters:
            filename: The output file path.
            charges: If True, writes charges instead of element symbols.
            highlight: If True, replaces elements with dummy labels based on their region. Helpful for visualization.
            region_labels: Dictionary mapping region integers (0, 1, 2) to dummy element strings.
            overwrite: If False, appends an incrementing number to the filename to prevent overwriting.
            precision: Number of decimal places to format coordinates and charges.
        """
        # Setup default dummy-atom labels for visual highlighting (e.g. in VMD or Avogadro).
        # Potassium (K) and Thorium (Th) are chosen as defaults arbitrarily.
        if region_labels is None:
            region_labels = {0: 'K', 1: 'Th', 2: ''}
            
        filepath = Path(filename).expanduser()
        
        # Auto-versioning: If overwrite is False, find the next available filename
        if not overwrite and filepath.exists():
            i = 1
            original_parent = filepath.parent
            original_stem = filepath.stem # e.g., 'my_cluster'
            original_suffix = filepath.suffix # e.g., '.xyz'
            
            while filepath.exists():
                # Reconstruct the path with an incrementing counter (e.g., 'my_cluster_1.xyz')
                filepath = original_parent / f"{original_stem}_{i}{original_suffix}"
                i += 1

        with open(filepath, 'w') as file:
            # Standard XYZ Header: Line 1 is total atoms, Line 2 is a title/comment
            file.write(f'{len(self)}\ntitle\n')
            
            for atom in self.atoms:
                # Format coordinates to a uniform width and decimal places
                coords_str = '  '.join(f'{c:{precision+5}.{precision}f}' for c in atom.coords)
                
                if charges:
                    # Overwrite the element symbol with the numerical charge value.
                    # This creates a "fake" XYZ file useful for reading charge distributions.
                    file.write(f'{atom.charge:{precision+3}.{precision}f}  {coords_str}\n')
                elif highlight and atom.region is not None:
                    # Substitute the true element with the region's dummy label
                    label = region_labels.get(atom.region, atom.element) or atom.element
                    file.write(f'{label:<2}  {coords_str}\n')
                else:
                    # Standard behavior: Write the true element symbol left-aligned to 2 characters
                    file.write(f'{atom.element:<2}  {coords_str}\n')

# --- Utility Functions ---

def make_supercell(material: Material, dimensions: List[int], center_type: str = None) -> Tuple[Cluster, Atom]:
    '''
    Replicate unitcell to obtain a supercell of the specified dimensions.
    
    Parameters:
        material: The Material object defining the unit cell and crystal properties.
        dimensions: A list of three integers [Nx, Ny, Nz] defining the replication (e.g. 3x3x3).
        center_type: Optional element string to center the resulting supercell on.
    '''
    if not (len(dimensions) == 3 and all(isinstance(dim, int) for dim in dimensions)):
        raise ValueError("Dimensions should be a list of three integers.")
    
    coords_seen = set()
    atoms = []
    
    # supercell generation: Iterates outward from 0 to cleanly anchor the center
    for l in range(-(dimensions[0] // 2), dimensions[0] // 2 + 1):
        for w in range(-(dimensions[1] // 2), dimensions[1] // 2 + 1):
            for h in range(-(dimensions[2] // 2), dimensions[2] // 2 + 1):
                for unit_atom in material.unitcell:
                    # Translate the unit cell atom coordinates by the lattice constant
                    new_coords = (
                        round(unit_atom.coords[0] + l * material.lattice_constant, material.precision),
                        round(unit_atom.coords[1] + w * material.lattice_constant, material.precision),
                        round(unit_atom.coords[2] + h * material.lattice_constant, material.precision)
                    )
                    
                    # Prevent duplicate atoms at cell boundaries
                    if new_coords not in coords_seen:
                        atoms.append(Atom(element=unit_atom.element, coords=new_coords))
                        coords_seen.add(new_coords)
                        
    cluster = Cluster(atoms)
    central_atom = None
    
    # Automatically locate the center and sort the cluster outwards from it
    if center_type:
        central_atom = cluster.find_central_atom(atom_type=center_type)
        cluster.atoms.sort(key=lambda a: a.dist_2(central_atom.coords))
        
    return cluster, central_atom

def get_coordinations(cluster: Cluster, material: Material) -> List[float]:
    '''
    Return the coordinations (expressed as a fraction of the bulk coordinations) of each atom.
    A fraction < 1.0 indicates an atom at the boundary/surface of the cluster.
    
    Parameters:
        cluster: The Cluster object to evaluate.
        material: The Material defining canonical coordinations and bond lengths.
    '''
    coords = cluster.get_coords()
    tree = cKDTree(coords) # Extremely fast spatial partitioning tree for neighbor searches
    cutoff = material.bond_length + material.tol

    coord_fractions = []
    for i, atom in enumerate(cluster.atoms):
        # Find all atoms within the physical bond radius
        neighbors = tree.query_ball_point(atom.coords, cutoff)
        
        # Exclude the atom itself (which is at distance 0)
        coord_count = len([j for j in neighbors if j != i])
        
        # Compare actual neighbors to theoretical bulk expectation
        coord_fraction = coord_count / material.coordination.get(atom.element, 1)
        coord_fractions.append(coord_fraction)
        
    return coord_fractions

def assign_charges(cluster: Cluster, material: Material, 
                   alt_charges: Dict[str, float] = None, 
                   coordination_scaling: bool = True) -> Cluster:
    '''
    Return the given cluster with baseline formal charges assigned.
    
    Parameters:
        cluster: The Cluster object to assign charges to.
        material: The Material object containing canonical bulk charges.
        alt_charges: Optional dictionary mapping elements to override charges 
                     (e.g., {'Cu': 0.5}).
        coordination_scaling: If True, geometrically scales the assigned charge 
                              by the atom's fractional coordination at boundaries.
    '''
    # Merge canonical charges with any provided overrides, leaving untouched elements at defaults
    active_charges = material.canonical_charges.copy()
    if alt_charges:
        active_charges.update(alt_charges)
        
    # Determine boundary scaling factors if requested, otherwise assume perfect 1.0 bulk
    coord_fractions = get_coordinations(cluster, material) if coordination_scaling else [1.0] * len(cluster)
    
    for atom, coord in zip(cluster.atoms, coord_fractions):
        base_charge = active_charges.get(atom.element, 0.0)
        atom.charge = round(base_charge * coord, material.precision)
        
    return cluster

def get_sphere(material: Material, rad: float, central_atom: Atom = None, 
               central_atom_type: str = None, tol: float = 1e-6, 
               remove_unbonded: bool = True, lattice: Cluster = None) -> Tuple[Cluster, Atom]:
    """
    Obtain a spherical cluster. Provide EITHER a specific central_atom OR a central_atom_type.
    
    Parameters:
        material: The underlying Material configuration.
        rad: The absolute radius of the sphere to cut.
        central_atom: An explicit Atom object to use as the absolute geometric origin.
        central_atom_type: Element string to automatically find and center on if central_atom is None.
        tol: Tolerance threshold for boundary inclusion.
        remove_unbonded: If True, strips boundary atoms that lose all bonds after the spherical cut.
        lattice: Optional pre-generated master supercell to optimize slicing.
    """
    # 1. Validate the provided lattice if one exists
    if lattice is not None:
        actual_center = central_atom if central_atom else lattice.find_central_atom(atom_type=central_atom_type)
        if not actual_center:
            raise ValueError("Could not determine a valid center from the provided lattice or inputs.")
            
        # Ensure the passed lattice actually encompasses the requested radius
        lattice_max_dist = max(atom.dist_2(actual_center.coords)**0.5 for atom in lattice.atoms) if lattice.atoms else 0.0
        if lattice_max_dist < rad:
            warnings.warn(
                f"The provided lattice (max radius ~{lattice_max_dist:.{material.precision}f}) is too small for the requested sphere radius ({rad:.{material.precision}f}). "
                f"Auto-generating a new lattice.",
                UserWarning
            )
            lattice = None  # Force auto-generation below

    # 2. Auto-generate the lattice if none was provided (or if the validation check failed)
    if lattice is None:
        # Calculate bounding box needed to safely encapsulate the sphere
        dim = int(2 * ((rad + material.tol) // material.lattice_constant) + 2 + 1) 
        # '(rad + material.tol) // material.lattice_constant' gives number of unitcells that fit in cluster
        # multiply by 2 to get diameter of cluster in unitcells
        # add 2 to give buffer that accounts for central atom possibly being at edge of unitcell
        # add 1 to make dim an odd number (so that there is a well-defined central unitcell)
        
        c_type = central_atom.element if central_atom else central_atom_type
        gen_lattice, gen_center = make_supercell(material, [dim]*3, center_type=c_type)
        
        if not gen_center:
            raise ValueError(f"Could not find a central atom of type {c_type} in the unit cell.")

        # If we explicitly pass a central atom, we must shift the generated lattice (anchored near origin)
        # to match the target coordinates in absolute space
        if central_atom:
            dx = central_atom.coords[0] - gen_center.coords[0]
            dy = central_atom.coords[1] - gen_center.coords[1]
            dz = central_atom.coords[2] - gen_center.coords[2]
            
            for atom in gen_lattice.atoms:
                atom.coords = (
                    round(atom.coords[0] + dx, material.precision),
                    round(atom.coords[1] + dy, material.precision),
                    round(atom.coords[2] + dz, material.precision)
                )
            actual_center = central_atom
        else:
            actual_center = gen_center
        lattice = gen_lattice

    # 3. Slice the spherical cluster out of our safe lattice
    # We sort a copy of the list to avoid mutating the user's master lattice ordering
    atoms_to_include = list(lattice.atoms)
    atoms_to_include.sort(key=lambda a: a.dist_2(actual_center.coords))
    
    include_atoms = []
    for atom in atoms_to_include:
        if atom.dist_2(actual_center.coords) < (rad + tol)**2:
            include_atoms.append(Atom(atom.element, atom.coords, atom.charge, atom.region))
        else:
            break # Optimized exit: since it's sorted, once we pass the radius, we're done
            
    cluster = Cluster(include_atoms)

    # Remove orphaned atoms at the boundary that lose all  connections due to the cut
    if remove_unbonded:
        coord_fractions = get_coordinations(cluster, material)
        cluster.atoms = [
            atom for i, atom in enumerate(cluster.atoms) 
            if coord_fractions[i] > 0.0
        ]
    
    return cluster, actual_center

def get_shell(cluster: Cluster, material: Material, shell_rad: float, lattice: Cluster = None) -> Cluster:
    """
    Obtain the set of atoms within a given distance of the cluster boundary.
    
    Parameters:
        cluster: The reference Cluster object.
        material: The underlying Material configuration.
        shell_rad: The distance outward from the cluster's boundary to encompass.
        lattice: Optional pre-generated bounding lattice to search within.
    """
    central_atom = cluster.find_central_atom()
    if not central_atom:
        return Cluster([]) 
        
    # Determine the absolute outer radius of the inner cluster to calculate total bounding needs
    cluster_max_rad = max(atom.dist_2(central_atom.coords)**0.5 for atom in cluster.atoms)
    required_rad = cluster_max_rad + shell_rad

    # Validate passed lattice size to prevent silent physical truncation
    if lattice is not None:
        lattice_max_rad = max(atom.dist_2(central_atom.coords)**0.5 for atom in lattice.atoms) if lattice.atoms else 0.0
        if lattice_max_rad < required_rad:
            warnings.warn(
                f"The provided lattice (max radius ~{lattice_max_rad:.{material.precision}f}) is too small for the requested shell (requires ~{required_rad:.{material.precision}f}). "
                f"Auto-generating a new lattice.",
                UserWarning
            )
            lattice = None

    # Generate a lightweight bounding lattice purely for spatial searching
    if lattice is None:
        lattice, _ = get_sphere(
            material=material, 
            rad=required_rad, 
            central_atom=central_atom,
            remove_unbonded=False # Keep grid raw; unbonded filtering wastes time here
        )

    # Proceed with the neighbor search
    cluster_coords = {tuple(round(c, material.precision) for c in a.coords) for a in cluster.atoms}
    
    # Filter out atoms already contained in the inner cluster
    lattice_filtered = [
        a for a in lattice.atoms 
        if tuple(round(c, material.precision) for c in a.coords) not in cluster_coords
    ]
    filtered_coords = [a.coords for a in lattice_filtered]
    
    # Fast exit if the boundary is empty
    if not filtered_coords:
        return Cluster([])
    
    # KDTree efficiently finds points within the exact shell geometry 
    tree = cKDTree(filtered_coords)
    neighbors_indices = tree.query_ball_point(cluster.get_coords(), shell_rad + material.tol)
    
    shell_atoms = []
    seen = set()
    
    # Flatten the tree output and grab unique atoms
    for index_list in neighbors_indices:
        for idx in index_list:
            if idx not in seen:
                seen.add(idx)
                orig_atom = lattice_filtered[idx]
                shell_atoms.append(Atom(orig_atom.element, orig_atom.coords))
                
    return Cluster(shell_atoms)

def get_layers(cluster: Cluster, material: Material, layers: int, lattice: Cluster = None) -> dict:
    """
    Iteratively finds atoms in each chemical layer (defined as atoms geometrically bonded 
    to the previous layer) stepping outwards from the given cluster (layer 0).
    
    Parameters:
        cluster: The base Cluster object representing layer 0.
        material: The underlying Material defining specific bond lengths.
        layers: Integer number of chemical bonds/layers to step outward.
        lattice: Optional pre-generated bounding lattice to search within.
    """
    central_atom = cluster.find_central_atom()
    if not central_atom:
        return {0: cluster.atoms}
        
    # The maximum physical extent of a layer is strictly bound by the material's bond length
    cluster_max_rad = max(atom.dist_2(central_atom.coords)**0.5 for atom in cluster.atoms)
    required_rad = cluster_max_rad + (layers * material.bond_length)

    # Validate passed lattice size to prevent truncating the outermost layers
    if lattice is not None:
        lattice_max_rad = max(atom.dist_2(central_atom.coords)**0.5 for atom in lattice.atoms) if lattice.atoms else 0.0
        if lattice_max_rad < required_rad:
            warnings.warn(
                f"The provided lattice (max radius ~{lattice_max_rad:.2f}) is too small for "
                f"the requested layers (requires ~{required_rad:.2f}). Auto-generating a new lattice.",
                UserWarning
            )
            lattice = None

    if lattice is None:
        lattice, _ = get_sphere(
            material=material, 
            rad=required_rad, 
            central_atom=central_atom,
            remove_unbonded=False
        )

    cluster_coords = {tuple(round(c, material.precision) for c in a.coords) for a in cluster.atoms}
    lattice_coords = [a.coords for a in lattice.atoms]

    tree = cKDTree(lattice_coords)
    prev_layers_coords = set(cluster_coords)
    result = {0: cluster.atoms}
    
    # Perform outward stepping neighbor search
    for i in range(1, layers + 1):
        result[i] = []
        
        # The next layer relies exclusively on the coordinates of the immediately preceding layer
        prev_coords = [a.coords for a in result[i-1]]
        if not prev_coords:
            break
        
        neighbors_indices = tree.query_ball_point(prev_coords, material.bond_length + material.tol)
        
        for index_list in neighbors_indices:
            for index in index_list:
                orig_atom = lattice.atoms[index]
                rounded_coords = tuple(round(c, material.precision) for c in orig_atom.coords)
                
                # Prevent back-stepping into inner shells
                if rounded_coords not in prev_layers_coords:
                    prev_layers_coords.add(rounded_coords)
                    result[i].append(Atom(element=orig_atom.element, coords=orig_atom.coords))
                    
    return result

def fully_coordinate(cluster: Cluster, material: Material, atom_type: str, lattice: Cluster = None) -> Cluster:
    """
    Finds all atoms of 'atom_type' that are not fully coordinated on the boundary 
    and appends the necessary capping counter-ions from the lattice to fulfill coordination rules.
    
    Parameters:
        cluster: The Cluster to cap.
        material: The Material defining bond lengths and chemistry.
        atom_type: The element string of the atoms to be fully coordinated.
        lattice: Optional reference master lattice to pull capping atoms from.
    """
    # Because get_layers natively handles the bounding box generation and safety fallbacks,
    # we just request a 1-layer outward search and parse the results.
    layers_dict = get_layers(cluster, material, layers=1, lattice=lattice)
    first_layer_atoms = layers_dict.get(1, [])

    # Filter the grabbed shell to strictly keep counter-ions
    new_atoms = [a for a in first_layer_atoms if a.element != atom_type]

    final_atoms = [Atom(a.element, a.coords, a.charge, a.region) for a in cluster.atoms]
    for new_a in new_atoms:
        final_atoms.append(new_a)
        
    return Cluster(final_atoms)
    
def partition(qm_region: Cluster, material: Material, 
              ecp_size: float = None, pc_rad: float = None, 
              ecp_shape: str = 'shell', ecp_element: str = None, 
              terminate_pc_element: str = None,
              mm_charges: Dict[str, float] = None, 
              lattice: Cluster = None,
              absolute_radii: str = None) -> Tuple[Cluster, float]:
    '''
    Assign atoms to QM (0), ECP (1), and PC (2) regions based on geometric boundaries.
    
    Parameters:
        ecp_shape: 
            - 'shell' (defined by an absolute distance outward from the QM surface)
            - 'sphere' (defined by a radius relative to the absolute QM center)
            - 'bonds' (defined by the number of bonds outward from QM)
        ecp_size: The thickness/radius of the ECP. Pass a float for 'shell'/'sphere', 
                  or an integer for 'bonds'.
        absolute_radii: Controls whether bounding radii are measured from the physical center.
            - None (default): All sizes are relative/additive to the previous shell.
            - 'ECP': Treats ecp_size as an absolute radius (only applies to 'sphere' shape).
            - 'PC': Treats pc_rad as an absolute radius.
            - 'MM': Treats both ecp_size and pc_rad as absolute radii.
        mm_charges: A dictionary to explicitly override canonical charges specifically 
                    for the MM environments (ECP/PC).
        lattice: Optional master supercell to optimize multi-region spatial slicing.
    '''
    # Parse the absolute radii toggle
    valid_abs_modes = [None, 'ECP', 'PC', 'MM']
    if absolute_radii not in valid_abs_modes:
        raise ValueError(f"absolute_radii must be one of {valid_abs_modes}")
        
    ecp_is_abs = absolute_radii in ('ECP', 'MM')
    pc_is_abs  = absolute_radii in ('PC', 'MM')

    # --- 1. Base QM setup ---
    qm_charge_check = sum(abs(atom.charge) for atom in qm_region.atoms)
    if qm_charge_check < 1e-6:
        warnings.warn("The qm_region appears to have no charges assigned.", UserWarning)

    qm_charge = sum(atom.charge for atom in qm_region.atoms)
    
    # Store rounded coordinates to prevent overlapping regions due to float drift
    qm_coords = {tuple(round(c, material.precision) for c in a.coords) for a in qm_region.atoms}
    final_atoms = []
    
    for atom in qm_region.atoms:
        atom.region = 0
        final_atoms.append(atom)

    central_atom = qm_region.find_central_atom()
    if not central_atom:
        return qm_region, 0.0

    qm_max_rad = max(atom.dist_2(central_atom.coords)**0.5 for atom in qm_region.atoms)

    # --- 2. ECP Generation ---
    ecp_coords = set()
    ecp_cluster = Cluster([])
    if ecp_size is not None:
        
        # Route logic based on desired shell shape
        if ecp_shape == 'shell':
            if ecp_is_abs:
                warnings.warn("absolute_radii applies to ECP, but is ignored for 'shell' shape. Use 'sphere' for absolute radii.", UserWarning)
            ecp_cluster = get_shell(qm_region, material, shell_rad=ecp_size, lattice=lattice)
            
        elif ecp_shape == 'bonds':
            if ecp_is_abs:
                warnings.warn("absolute_radii applies to ECP, but is ignored for 'bonds' shape. Use 'sphere' for absolute radii.", UserWarning)
            layers_dict = get_layers(qm_region, material, layers=int(ecp_size), lattice=lattice)
            ecp_atoms = [Atom(a.element, a.coords) for i, layer in layers_dict.items() if i > 0 for a in layer]
            ecp_cluster = Cluster(ecp_atoms)
            
        else: # 'sphere'
            bound_rad = ecp_size if ecp_is_abs else qm_max_rad + ecp_size
            ecp_cluster, _ = get_sphere(material, rad=bound_rad, central_atom=central_atom, lattice=lattice)
            
        # Strictly strip out the internal QM coords from the newly cut layer
        ecp_cluster.atoms = [
            a for a in ecp_cluster.atoms 
            if tuple(round(c, material.precision) for c in a.coords) not in qm_coords
        ]

        if ecp_element:
            ecp_cluster.atoms = [a for a in ecp_cluster.atoms if a.element == ecp_element]

        assign_charges(ecp_cluster, material, alt_charges=mm_charges, coordination_scaling=False)
        
        for atom in ecp_cluster.atoms:
            atom.region = 1
            final_atoms.append(atom)
            ecp_coords.add(tuple(round(c, material.precision) for c in atom.coords))

    # --- 3. PC Generation ---
    if pc_rad is not None:
        # Determine if PC boundary is absolute from origin or additive from previous shell
        if pc_is_abs:
            total_pc_rad = pc_rad
        else:
            if len(ecp_cluster.atoms) > 0:
                base_rad = max(a.dist_2(central_atom.coords)**0.5 for a in ecp_cluster.atoms)
            else:
                base_rad = qm_max_rad
            total_pc_rad = base_rad + pc_rad
            
        pc_cluster, _ = get_sphere(material, rad=total_pc_rad, central_atom=central_atom, lattice=lattice)
        
        # Termination toggle
        if terminate_pc_element:
            counter_ions = [e for e in material.canonical_charges.keys() if e != terminate_pc_element]
            
            if len(counter_ions) == 1:
                pc_cluster = fully_coordinate(pc_cluster, material, atom_type=counter_ions[0], lattice=lattice)
            elif len(counter_ions) > 1:
                raise NotImplementedError(
                    f"Automatic PC termination is currently only supported for binary materials. "
                    f"Found multiple potential counter-ions {counter_ions} for the target termination element '{terminate_pc_element}'. "
                )

        assign_charges(pc_cluster, material, alt_charges=mm_charges, coordination_scaling=True)

        # Strip out the inner regions AFTER capping to prevent internal capping artifacts
        for atom in pc_cluster.atoms:
            rounded_coords = tuple(round(c, material.precision) for c in atom.coords)
            if rounded_coords not in qm_coords and rounded_coords not in ecp_coords:
                atom.region = 2
                final_atoms.append(atom)

    # Wrap up in a final master Cluster and sort outward by region, then by distance
    final_cluster = Cluster(final_atoms)
    final_cluster.atoms.sort(key=lambda a: (a.region, a.dist_2(central_atom.coords)))
    
    # --- 4. Final Neutralization Pass ---
    if mm_charges:
        final_cluster = adjust_charges(final_cluster, material, make_neutral=True)
    
    return final_cluster, qm_charge

def find_indices(cluster: Cluster, lattice: Cluster, material: Material, use_slices: bool = False) -> list:
    '''
    Map a sub-cluster back to its original master lattice to obtain its absolute array indices.
    Returns either a flat list of integers or a compressed list of slice objects.
    
    Parameters:
        cluster: The subset Cluster whose atoms need to be located.
        lattice: The reference master Cluster containing all atoms.
        material: The Material used for precision matching.
        use_slices: If True, compresses contiguous indices into Python slice() objects.
    '''
    # Fast hash-map to align coordinates, avoiding O(N^2) search loops
    lattice_index_map = {
        tuple(round(c, material.precision) for c in atom.coords): i 
        for i, atom in enumerate(lattice.atoms)
    }
    
    indices = []
    for atom in cluster.atoms:
        coords_key = tuple(round(c, material.precision) for c in atom.coords)
        if coords_key in lattice_index_map:
            indices.append(lattice_index_map[coords_key])
            
    if len(indices) != len(cluster.atoms):
        raise ValueError("The lattice was insufficient to find indices for all atoms.")
        
    # Compress contiguous integer ranges into Python slice() objects for concise PySCF integration
    if use_slices:
        result = []
        indices = sorted(set(indices))
        if not indices: return result
        
        start = prev = indices[0]
        for index in indices[1:]:
            if index == prev + 1:
                prev = index
            else:
                result.append(start if start == prev else slice(start, prev + 1))
                start = prev = index
        result.append(start if start == prev else slice(start, prev + 1))
        return result
        
    return sorted(indices)

def adjust_charges(
    cluster: Cluster, 
    material: Material, 
    charge_shift: float = None, 
    make_neutral: bool = False
) -> Cluster:
    '''
    Applies mathematical corrections to the boundary (under-coordinated) atoms to fix physical artifacts.
    Requires exactly one mode: explicit overall charge_shift, or make_neutral to automatically eliminate net charge.
    
    Parameters:
        cluster: The Cluster to adjust.
        material: The Material defining coordination logic and precision.
        charge_shift: A total float value to distribute evenly across under-coordinated boundary atoms.
        make_neutral: If True, automatically calculates and applies the necessary shift to achieve exactly 0.0 net charge.
    '''
    if sum([charge_shift is not None, make_neutral]) != 1:
        raise ValueError("Specify exactly one mode: charge_shift or make_neutral.")
        
    # Isolate boundary atoms via coordination deficit
    coord_fractions = get_coordinations(cluster, material)
    under_coord_indices = [i for i, c in enumerate(coord_fractions) if c < 1.0]
    
    # Fast exit if the cluster is a perfect bulk cutout
    if not under_coord_indices:
        if make_neutral and abs(sum(a.charge for a in cluster.atoms)) <= material.tol:
            return cluster
        raise ValueError("No under-coordinated atoms found. Cannot apply charge shift.")

    # Calculate net required delta
    if make_neutral:
        tot_charge = sum(atom.charge for atom in cluster.atoms)
        total_shift = -tot_charge if abs(tot_charge) > material.tol else 0.0
    else:
        total_shift = charge_shift
        
    # Evenly distribute the inverse total charge purely across the jagged boundaries
    if total_shift != 0.0:
        shift_per_atom = total_shift / len(under_coord_indices)
        for i in under_coord_indices:
            cluster.atoms[i].charge = round(cluster.atoms[i].charge + shift_per_atom, material.precision)

    return cluster

def find_qm_SKZCAM(material: Material, central_atom_type: str, type_target: str, upper_bound: int) -> Dict[int, float]:
    '''
    Sweeps outward to locate viable QM regions according to the SKZCAM procedure outlined in Shi et al., 2022.
    Returns a mapping of {atom_count: radius}.
    
    Parameters:
        material: The Material crystal definition.
        central_atom_type: The element type to center the sweeping spheres on.
        type_target: The element type to count for viable regions.
        upper_bound: The maximum number of target atoms to search up to.
    '''
    num_target_in_unitcell = sum(1 for atom in material.unitcell if atom.element == type_target)
    
    # Critical safeguard against infinite memory expansion
    if num_target_in_unitcell == 0:
        raise ValueError(f"Target atom '{type_target}' not found in the unit cell.")

    # Calculate unit cell volume to find atomic density
    unit_cell_volume = material.lattice_constant ** 3
    target_density = num_target_in_unitcell / unit_cell_volume
    
    # V = (4/3) * pi * r^3 -> r = [V / (4/3 * pi)]^(1/3)
    # We need a volume that holds 'upper_bound' target atoms
    required_volume = upper_bound / target_density
    r_guess = (required_volume * (3 / (4 * math.pi))) ** (1/3)
    
    # We will add a buffer as necessary in the following loop to account for discrete geometric spacing
    lattice_rad = r_guess
    
    # Adaptive fallback loop (usually only runs once due to the mathematical guess)
    while True:
        lattice, central_atom = get_sphere(material, rad=lattice_rad, central_atom_type=central_atom_type)
        
        total_available_targets = sum(1 for atom in lattice.atoms if atom.element == type_target)
        
        if total_available_targets < upper_bound:
            lattice_rad += material.lattice_constant
            continue
            
        break 
    
    # Sort before the sweep
    lattice.atoms.sort(key=lambda atom: atom.dist_2(central_atom.coords))
    
    # Sweep through sorted atoms, identifying complete shells where radii change
    tot_target = 0
    current_rad_2 = None
    result = {}
    
    for atom in lattice.atoms:
        rad_2 = round(atom.dist_2(central_atom.coords), material.precision)
        if atom.element == type_target:
            # When distance shifts, log the total count for the previous concentric shell
            if current_rad_2 != rad_2 and current_rad_2 is not None:
                result[tot_target] = round(current_rad_2**0.5, material.precision)
            tot_target += 1
            current_rad_2 = rad_2

    # Catch and log the final shell after the loop terminates
    if current_rad_2 is not None:
        result[tot_target] = round(current_rad_2**0.5, material.precision)

    return {k: v for k, v in result.items() if k <= upper_bound}

def make_qm_SKZCAM(material: Material, type_target: str, central_atom_type: str, num_target: int) -> Tuple[Cluster, Atom]:
    '''
    Uses the output of find_qm_SKZCAM to physically construct the QM region.
    
    Parameters:
        material: The Material crystal definition.
        type_target: The element type to target for the atom count characterizing viable QM regions.
        central_atom_type: The element to place at the absolute center of the cluster.
        num_target: The exact target number of atoms to encompass (must be a valid SKZCAM QM region).
    '''
    qm_radii = find_qm_SKZCAM(material, central_atom_type, type_target, upper_bound=num_target)
    
    if num_target not in qm_radii:
        raise ValueError("The number of target atoms desired is not possible. Use find_qm_SKZCAM to view viable regions.")
        
    rad = qm_radii[num_target]
    
    # Generate the base cluster at the appropriate radius
    qm_region, qm_center = get_sphere(material, rad=rad, central_atom_type=central_atom_type)
    
    # Cap dangling boundary bonds to resolve formal states
    qm_region = fully_coordinate(qm_region, material, atom_type=type_target)
    qm_region = assign_charges(qm_region, material, coordination_scaling=False)
    
    return qm_region, qm_center

