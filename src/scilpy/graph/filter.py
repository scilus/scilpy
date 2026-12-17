import numpy as np

def remove_orphan_nodes(csr_graph, node_to_voxel, voxel_to_node):
    """
    Remove nodes with no connections from a graph built with fODFs. 
    Updates node_to_voxel and voxel_to_node to reflect the new node IDs.

    Parameters
    ----------
    csr_graph : scipy.sparse.csr_array
        Sparse adjacency matrix of shape (n_nodes, n_nodes).
    node_to_voxel : np.ndarray, shape (n_nodes, 4)
        Maps node ID to [x, y, z, direction_index].
    voxel_to_node : np.ndarray, shape (x, y, z, n_dirs)
        Maps voxel + direction index to node ID (or -1 if no node).

    Returns
    -------
    csr_filtered : scipy.sparse.csr_array
        Sparse adjacency matrix without orphan nodes.
    node_to_voxel_filtered : np.ndarray, shape (n_kept, 4)
        Updated node_to_voxel for kept nodes only.
    voxel_to_node_updated : np.ndarray, shape (x, y, z, n_dirs)
        Updated voxel_to_node with remapped node IDs (-1 for removed nodes).
    """
    n_total = csr_graph.shape[0]

    # A node is kept if it has at least one outgoing (row) or incoming
    # (column) edge.
    row_sums = np.array(csr_graph.sum(axis=1)).flatten()
    col_sums = np.array(csr_graph.sum(axis=0)).flatten()
    node_mask = (row_sums > 0) | (col_sums > 0)

    # Keep only the rows and columns of the kept nodes
    csr_filtered = csr_graph[node_mask][:, node_mask]

    # node_to_voxel may have more rows than the graph has nodes,
    # so truncate it to n_total before filtering    
    node_to_voxel_filtered = node_to_voxel[:n_total][node_mask]

    # Old ID -> new ID: kept nodes are renumbered 0, 1, 2, ...
    # and removed nodes map to -1
    old_to_new = np.full(n_total, -1, dtype=int)
    old_to_new[node_mask] = np.arange(node_mask.sum())

    # Remap the node IDs in voxel_to_node. Empty slots (-1) and IDs
    # outside the graph are set to -1.    
    voxel_to_node_updated = voxel_to_node.copy()
    valid = (voxel_to_node >= 0) & (voxel_to_node < n_total)
    voxel_to_node_updated[valid] = old_to_new[voxel_to_node[valid]]
    voxel_to_node_updated[~valid] = -1

    return csr_filtered, node_to_voxel_filtered, voxel_to_node_updated