import numpy as np
from dipy.reconst.shm import sh_to_sf
from scipy.sparse import coo_array
from scipy.ndimage import binary_dilation

from dipy.data import get_sphere
from dipy.reconst.bingham import sf_to_bingham, _single_bingham_to_sf
from dipy.reconst.shm import sh_to_sf, calculate_max_order


def build_sparse_array(nodes_mask, sh, sh_basis, is_legacy, threshold, nufo_max, max_turn_deg, wm_mask=None, gm_mask=None):
    """
    Build the sparse array for a given set of nodes, with weights.
    For each voxel in nodes_mask, one node is created per fiber orientation.
    Each node is connected to all other nodes in its voxel's neighborhood.
    Neighborhood size is 5x5x5 voxels. 

    Parameters
    ----------
    nodes_mask : np.ndarray
        Binary mask of voxels that will be graph nodes. Neighboring voxels 
        outside the mask can still be connected to as targets.
    sh : ndarray
        Spherical harmonics volume. Ex: ODF or fODF.
    sh_basis : str
        Name of the SH basis convention.
    is_legacy : bool
        Whether to use the legacy SH basis convention.
    threshold : float
        Minimum edge cost below which an edge is discarded.
    nufo_max : int
        Maximum number of fiber orientations per voxel.
    wm_mask : np.ndarray, optional
        White matter mask, used to constrain edge cost computation.
    gm_mask : np.ndarray, optional
        Gray matter mask or probability map, with values in [0, 1].
        Used only when wm_mask is also given.

    Returns
    -------
    csr : scipy.sparse.csr_array
        Normalized sparse adjacency matrix. Edge costs are stored as 1/weight so that
        shortest-path algorithms minimize cost.
    node_to_voxel : np.ndarray
        Maps each node ID to its voxel coordinates and direction index:
        node_to_voxel[node_id] = [x, y, z, direction_index].
    voxel_to_node : np.ndarray
        Maps each voxel and direction index to a node ID:
        voxel_to_node[x, y, z, i] = node_id, or -1 if no node exists.
    peak_dirs : np.ndarray
        Peak direction of each node.
        peak_dirs[x, y, z, lobe_index] = [i, j ,k]
    """

    # Create a mask that will include neighboring voxels of nodes with a graph label
    footprint = np.ones((5, 5, 5), dtype=bool)
    expanded_mask = binary_dilation(nodes_mask, structure=footprint)

    sphere = get_sphere(name="repulsion724")

    sf = np.zeros(sh.shape[:3] + (len(sphere.vertices),))
    sf[expanded_mask] = sh_to_sf(sh[expanded_mask], sphere,
                                 sh_order_max=calculate_max_order(
                                     sh.shape[-1]),
                                 basis_type=sh_basis, legacy=is_legacy)

    bingham_metrics = sf_to_bingham(sf, sphere, 25, mask=expanded_mask,
                                    npeaks=nufo_max, min_sep_angle=25)
    bingham_params = bingham_metrics.model_params

    peak_dirs = bingham_metrics.peak_dirs

    # Directed graph : Each lobe has two directions ("up" and "down")
    # We will have one graph node per direction
    n_nodes_per_voxel = nufo_max * 2

    # The maximum theoritical number of edges.
    # 98 is the number of neighboring voxels after excluding the 26
    # duplicate directions from the 5x5x5 neighborhood (e.g. (1, 0, 0)
    # and (2, 0, 0))
    # We divide by 2 to exclude opposite directions and then again by 
    # 2 to exclude voxels located behind the current ODF lobe because all
    # those edges will be rejected, hence the division by 4. 
    n_edges = int(nodes_mask.sum() * 98 * (n_nodes_per_voxel ** 2)/4)

    rows = np.zeros((n_edges), dtype=int)
    cols = np.zeros((n_edges), dtype=int)
    edge_costs = np.zeros((n_edges), dtype=float)

    n_nodes = int(expanded_mask.sum()) * n_nodes_per_voxel

    voxel_to_node = np.full(
        (nodes_mask.shape[0], nodes_mask.shape[1], nodes_mask.shape[2], n_nodes_per_voxel), -1, dtype=np.int32)
    # Shape (n_nodes, 4) because we store spatial position and dir index
    # for each node. (x, y, z, dir_index)
    node_to_voxel = np.zeros((n_nodes, 4), dtype=int)

    node_count = 0
    # Create nodes for every voxel and their neighbors
    for voxel in np.argwhere(expanded_mask):
        x, y, z = voxel
        # Create a node for every peak direction
        for i in range(n_nodes_per_voxel):
            voxel_to_node[x, y, z, i] = node_count
            node_to_voxel[node_count] = [x, y, z, i]
            node_count = node_count + 1

    count = 0
    progress = 0
    for voxel in np.argwhere(nodes_mask):
        nodes = voxel_to_node[tuple(voxel)]
        # Adds possibility of an edge to the actual node closest neighbor in 98 directions
        neighbors, directions = _get_neighbors(
            voxel, voxel_to_node=voxel_to_node)
        for node in nodes:
            for i, neighbor in enumerate(neighbors):
                weight = _compute_weight_bingham(
                    node, neighbor, directions[i], sphere, bingham_params, node_to_voxel, 
                    max_turn_deg, wm_mask=wm_mask, gm_mask=gm_mask)
                dist = np.linalg.norm(directions[i])
                if weight * dist >= threshold:
                    rows[count] = node
                    cols[count] = neighbor
                    # We will later want to minimize the path cost
                    edge_costs[count] = 1/weight
                    count = count + 1
            progress += 98 * n_nodes_per_voxel
        print(f"\r{progress}/{n_edges*4}  ({100*progress/(n_edges*4):.1f}%)",
              end="", flush=True)

    n_total = int(voxel_to_node.max()) + 1

    coo = coo_array((edge_costs[:count], (rows[:count], cols[:count])),
                    shape=(n_total, n_total)
                    )

    # Convert to a CSR as CSRs are easier to work with
    csr = coo.tocsr()

    # Normalization
    csr = _normalize_graph(csr)

    return csr, node_to_voxel, voxel_to_node, peak_dirs


def _compute_weight_bingham(start, end, direction, sphere, bingham_params, node_to_voxel, max_turn_deg, wm_mask=None, gm_mask=None, theta_max=4*np.pi/98, alpha=1):
    """
    Compute the edge weight from a start node to an end node using the
    Bingham-fitted lobes of the ODFs. Each node is one oriented ODF lobe in a voxel.

    The weight is set to 0 if the step does not point forward for both
    oriented lobes, or if the turning angle between them is too large. Otherwise:

        weight = pmat * sqrt(p_start * p_end) / ||direction||

    where p_start and p_end are the fractions of each lobe's mass inside a
    cone around the step direction, and pmat is the tissue probability term.
    This is a modified version of the equations in reference [2].

    Parameters
    ----------
    start : int
        ID of the starting node.
    end : int 
        ID of the target node. 
    direction : np.ndarray
        Vector from the start node's voxel to the end node's voxel.
        It must not be normalized.
    sphere : Sphere
        The sphere providing discrete directions for evaluation.
    bingham_params : np.ndarray of shape [X, Y, Z, nufo, 12]
        Bingham parameters of each ODF lobe in each voxel. Indices 3:6 of
        the last axis hold the lobe's peak direction.
    node_to_voxel : np.ndarray
        Maps each node ID to its voxel coordinates and direction index:
        node_to_voxel[node_id] = [x, y, z, direction_index]. The direction
        index encodes the lobe index and its orientation (+1 or -1) and is
        decoded with `_get_lobe_id`.
    max_turn_deg : float
        Maximum turning angle allowed between the two oriented peaks, in
        degrees, for a step of length 1. The actual threshold grows with
        the step length: max_turn_deg * (1 + log10(||direction||)).
    wm_mask : np.ndarray of shape (X, Y, Z), optional
        White matter mask or probability map, with values in [0, 1].
        If None, every node is treated as white matter (pmat = 1).
    gm_mask : np.ndarray of shape (X, Y, Z), optional
        Gray matter mask or probability map, with values in [0, 1].
        Used only when wm_mask is also given.
    theta_max : float, optional
        Half-angle of the cone around the step direction, in radians.
        Default values comes from reference [2].
    alpha : float, optional
        Weight given to white matter relative to gray matter in pmat.
        Used only when both wm_mask and gm_mask are given. Default is 1.

    Returns
    -------
    weight : float
        Non-negative weight of the edge from start to end. A higher weight
        means a higher probability that the two nodes are connected.

    References
    -------
    [1] Iturria-Medina et al. Characterizing brain anatomical connections
    using diffusion weighted MRI and graph theory, Neuroimage, 2007.
    [2] Sotiropoulos et al. Brain tractography using Q-ball imaging and graph theory: 
    Improved connectivities through fibre crossings via a model-based approach, 
    Neuroimage, 2009
    """

    # Get voxel and direction id ([x, y, z, direction_index])
    vox_start = node_to_voxel[start]
    vox_end = node_to_voxel[end]

    # Compute the tissue probaility term for both nodes
    # Equations are from reference [1]
    if wm_mask is not None and gm_mask is not None:
        pmat_start = (alpha * wm_mask[tuple(vox_start[:3])] + gm_mask[tuple(
            vox_start[:3])])/(1 + (alpha - 1) * wm_mask[tuple(vox_start[:3])])
        pmat_end = (alpha * wm_mask[tuple(vox_end[:3])] + gm_mask[tuple(vox_end[:3])])/(
            1 + (alpha - 1) * wm_mask[tuple(vox_end[:3])])
        pmat = pmat_start * pmat_end
    elif wm_mask is not None:
        # Probability of both nodes being in the white matter
        pmat_start = wm_mask[tuple(vox_start[:3])]
        pmat_end = wm_mask[tuple(vox_end[:3])]
        pmat = pmat_start * pmat_end
    else:
        # If no mask is given, we assume that all nodes are part of the white matter
        pmat = 1

    # Define a cone to calculate the alignments of the ODFs
    direction = np.asarray(direction, dtype=float)
    dir_norm = np.linalg.norm(direction)
    direction = direction / dir_norm
    mask = np.dot(sphere.vertices, direction) > np.cos(theta_max)

    lobe_id_start, orientation_start = _get_lobe_id(vox_start[3])
    lobe_id_end, orientation_end = _get_lobe_id(vox_end[3])

    lobe_params_start = bingham_params[vox_start[0],
                                       vox_start[1], vox_start[2], lobe_id_start]
    lobe_params_end = bingham_params[vox_end[0],
                                     vox_end[1], vox_end[2], lobe_id_end]

    d_start = orientation_start * lobe_params_start[3:6]
    d_end = orientation_end * lobe_params_end[3:6]

    # The step must go forward for both oriented nodes
    if np.dot(direction, d_start) <= 0 or np.dot(direction, d_end) <= 0:
        return 0.0

    cos_turn = np.dot(d_start, d_end)
    turn = np.degrees(np.arccos(np.clip(cos_turn, -1, 1)))

    if turn > (max_turn_deg * (1 + np.log10(dir_norm))):
        return 0.0

    p_end = _lobe_mass_in_cone(lobe_params_end, sphere, mask)
    p_start = _lobe_mass_in_cone(lobe_params_start, sphere, mask)

    # Both lobes must be aligned with the step.
    pdiff = np.sqrt(p_start * p_end)

    weight = float(pmat * pdiff / dir_norm)

    return weight


def _get_lobe_id(direction_index):
    """
    Decode a node's direction index into its lobe index and orientation.

    Each lobe has two nodes, one per orientation: nodes 2k and 2k + 1
    both belong to lobe k. Even indices are "up" (+1) and odd indices
    are "down" (-1).

    Parameters
    ----------
    direction_index : int
        Direction index of the node (4th column of node_to_voxel).

    Returns
    -------
    lobe_id : int
        Index of the lobe in the voxel.
    orientation : int
        +1 for "up", -1 for "down".
    """

    lobe_id = int(np.floor(direction_index/2))

    is_up = direction_index % 2 == 0
    if is_up:
        return lobe_id, 1
    return lobe_id, -1


def _lobe_mass_in_cone(lobe_params, sphere, mask):
    """
    Compute the fraction of a Bingham lobe's mass inside a cone.

    The lobe is evaluated on the sphere's vertices. Because a lobe is
    antipodally symmetric, the total is halved so that the fraction is
    measured against a single hemisphere.

    Parameters
    ----------
    lobe_params : np.ndarray of shape (12,)
        Bingham parameters of the lobe: f0, k1, k2, the peak direction
        (3:6), mu1 (6:9) and mu2 (9:12).
    sphere : Sphere
        Sphere on which the lobe is evaluated.
    mask : np.ndarray of bool
        True for the sphere vertices inside the cone.

    Returns
    -------
    fraction : float
        Fraction of the lobe's mass inside the cone, between 0 and 1.
        Returns 0 if the lobe is empty.
    """
    f0 = lobe_params[0]
    k1 = lobe_params[1]
    k2 = lobe_params[2]
    mu1 = lobe_params[6:9]
    mu2 = lobe_params[9:12]
    sf = _single_bingham_to_sf(f0, k1, k2, mu1, mu2, sphere.vertices)
    total = np.sum(sf)/2
    if total <= 0:
        return 0.0
    # Fraction of the lobe inside the cone
    return np.sum(sf[mask]) / total


def _get_neighbors(voxel, voxel_to_node):
    """
    Get the nodes of the voxels neighboring a given voxel.

    The neighborhood is the 5x5x5 cube, without the offsets that only repeat
    a direction of the inner 3x3x3 cube (e.g. (2, 0, 0) = 2 * (1, 0, 0)).
    This leaves 98 unique directions.

    Parameters
    ----------
    voxel : np.ndarray
        Coordinates (x, y, z) of the center voxel.
    voxel_to_node : np.ndarray of shape (X, Y, Z, n_nodes_per_voxel)
        Node IDs of each voxel, with -1 for empty slots.

    Returns
    -------
    neighbors : list of int
        IDs of the neighboring nodes.
    directions : list of list of int
        Offset [dx, dy, dz] from the center voxel to each neighbor's
        voxel, in the same order as neighbors.
    """

    x, y, z = voxel
    shape = voxel_to_node.shape[:3]
    neighbors = []
    directions = []
    for x_offset in range(-2, 3):
        for y_offset in range(-2, 3):
            for z_offset in range(-2, 3):
                if x_offset % 2 == 0 and y_offset % 2 == 0 and z_offset % 2 == 0:
                    continue
                nx, ny, nz = x + x_offset, y + y_offset, z + z_offset
                if not (0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]):
                    continue

                neighbor_voxel = [nx, ny, nz]
                neighbor_nodes = voxel_to_node[tuple(neighbor_voxel)]

                for neighbor_node in neighbor_nodes:
                    if neighbor_node != -1:
                        neighbors.append(neighbor_node)
                        directions.append([x_offset, y_offset, z_offset])
    return neighbors, directions


def _normalize_graph(csr):
    """
    Scale the edge costs to keep them below 1.

    Parameters
    ----------
    csr : scipy.sparse.csr_matrix
        Weighted adjacency matrix of the graph.

    Returns
    -------
    csr_norm : scipy.sparse.csr_matrix
        Same matrix, with every edge cost divided by the largest one.
    """

    if csr.max() > 1:
        scale = 1.0 / max(csr.max(), 1e-10)
        csr_norm = csr * scale
        return csr_norm

    return csr
