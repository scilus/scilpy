import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.ndimage import binary_dilation
import nibabel as nib


def solve_dijkstra_single_path(graph, node_to_voxel, voxel_to_node, nodes_mask, start_node=None, exit_mask=None):
    """
    Computes the shortest paths from one node to any node in the exit mask.
    
    Parameters
    ----------
    graph : scipy.sparse.csr_array
        Normalized sparse adjacency matrix. Smaller weights must correspond
        to a better path.
    node_to_voxel : np.ndarray
        Maps each node ID to its voxel coordinates and direction index:
        node_to_voxel[node_id] = [x, y, z, direction_index].
    voxel_to_node : np.ndarray
        Maps each voxel and direction index to a node ID:
        voxel_to_node[x, y, z, i] = node_id, or -1 if no node exists.
    nodes_mask : np.ndarray
        Binary mask of which voxels are assigned to graph tracking.
    start_node : int, optional
        Starting point from which we calculate the shortest path.
    exit mask : np.ndarray, optional
        Allowed endpoints for the shortest path.
    
    Returns
    -------
    path_node : np.ndarray
        Shortest path, represented as a list of nodes.
    """

    # Create exit mask if not provided
    if exit_mask is None:
        footprint = np.ones((5, 5, 5), dtype=bool)
        expanded_mask = binary_dilation(nodes_mask, structure=footprint)
        exit_mask = expanded_mask & ~nodes_mask

    targets = []
    for voxel in np.argwhere(exit_mask):
        nodes = voxel_to_node[tuple(voxel)]
        for node in nodes:
            if node != -1:
                targets.append(node)

    dist_matrix, predecessors = dijkstra(graph,
                                         directed=True,
                                         indices=start_node,
                                         return_predecessors=True)

    # Keep only the targets that can be reached from start_node
    reachable = [t for t in targets
                 if np.isfinite(dist_matrix[t]) and t != start_node]
    if not reachable:
        return None

    best_target = min(
        reachable,
        key=lambda t: dist_matrix[t] /
        _path_length(predecessors, start_node, t, node_to_voxel)
    )

    path_node = _get_path(predecessors, start_node, best_target)

    return path_node


def solve_dijkstra_multiple_paths(graph, node_to_voxel, voxel_to_node, nodes_mask, start_node=None, exit_mask=None, nb_paths=100):
    """
    Computes the shortest paths from one node to multiple nodes in the exit mask.

    Parameters
    ----------
    graph : scipy.sparse.csr_array
        Normalized sparse adjacency matrix. Smaller weights must correspond
        to a better path.
    node_to_voxel : np.ndarray
        Maps each node ID to its voxel coordinates and direction index:
        node_to_voxel[node_id] = [x, y, z, direction_index].
    voxel_to_node : np.ndarray
        Maps each voxel and direction index to a node ID:
        voxel_to_node[x, y, z, i] = node_id, or -1 if no node exists.
    nodes_mask : np.ndarray
        Binary mask of which voxels are assigned to graph tracking.
    start_node : int, optional
        Starting point from which we calculate the shortest path.
    exit mask : np.ndarray, optional
        Allowed endpoints for the shortest path.
    nb_paths : int, optional
        Number of paths to be returned, or number of endpoints

    Returns
    -------
    path_node : np.ndarray
        Shortest paths, represented as a list of lists of nodes.
        Paths are sorted from shortest to longest. 
    """

    # Create exit mask if not provided
    if exit_mask is None:
        footprint = np.ones((5, 5, 5), dtype=bool)
        expanded_mask = binary_dilation(nodes_mask, structure=footprint)
        exit_mask = expanded_mask & ~nodes_mask

    targets = []
    for voxel in np.argwhere(exit_mask):
        nodes = voxel_to_node[tuple(voxel)]
        for node in nodes:
            if node != -1:
                targets.append(node)

    dist_matrix, predecessors = dijkstra(graph,
                                         directed=True,
                                         indices=start_node,
                                         return_predecessors=True)

    reachable = [t for t in targets
                 if dist_matrix[t] != np.inf and predecessors[t] != -9999]

    scored = sorted(
        reachable,
        key=lambda t: dist_matrix[t] /
        _path_length(predecessors, start_node, t, node_to_voxel)
    )

    shortest_paths_node = [_get_path(predecessors, start_node, t)
                           for t in scored[:nb_paths]]

    return shortest_paths_node


def _path_length(predecessors, start, end, node_to_voxel):
    """
    Compute the length of the shortest path from start to end, in voxels.

    Parameters
    ----------
    predecessors : np.ndarray
        Predecessor of each node on the shortest paths from start,
        with -9999 where there is none.
    start : int
        ID of the start node.
    end : int
        ID of the end node.
    node_to_voxel : np.ndarray of shape (n_nodes, 4)
        Voxel coordinates and direction index of each node.

    Returns
    -------
    length : float
        Sum of the distances between consecutive voxels on the path.
    """

    length = 0.0
    node = end
    while node != start:
        prev = predecessors[node]
        if prev == -9999:
            # No path from start to end
            return np.inf
        length += np.linalg.norm(node_to_voxel[node, :3]
                                 - node_to_voxel[prev, :3])
        node = prev
    return max(length, 1e-6)


def _get_path(predecessors, start, end):
    """
    Rebuild the shortest path from start to end.

    Parameters
    ----------
    predecessors : np.ndarray
        Predecessor of each node on the shortest paths from start,
        with -9999 where there is none.
    start : int
        ID of the start node.
    end : int
        ID of the end node.

    Returns
    -------
    path : list of int or None
        Node IDs from start to end, or None if there is no path.
    """
    path = []
    node = end
    while node != start:
        if node == -9999:
            return None
        path.append(node)
        node = predecessors[node]
    path.append(start)
    return path[::-1]


def path_is_valid(path_voxel, max_angle_deg=60.0):
    """
    Checks the angle between every pair of two consecutive points
    in a path. Returns False if an angle is greater than a certain
    threshold.

    Parameters
    ----------
    path_voxel : np.ndarray
        The path, represented as a list of voxels. 
    max_angle_deg : float, optional
        The maximum tolerated angle. 
    """

    max_angle_rad = np.cos(np.radians(max_angle_deg))
    prev_direction = None
    for i in range(len(path_voxel) - 1):
        direction = path_voxel[i + 1] - path_voxel[i]
        dir_norm = direction / np.linalg.norm(direction)

        if prev_direction is not None:
            dot = np.dot(dir_norm, prev_direction)
            if dot < max_angle_rad:
                return False

        prev_direction = dir_norm
    return True
