import numpy as np
from scipy.sparse import csr_array

def save_graph(filename, csr, node_to_voxel, voxel_to_node, nodes_mask, affine, peak_dirs):
    """
    Save a sparse graph and its node mapping arrays to a single .npz file.
    Parameters
    ----------
    filename : str
        Output file path.
    csr : scipy.sparse.csr_array
        Sparse adjacency matrix.
    node_to_voxel : np.ndarray
        Maps each node ID to [x, y, z, direction_index].
    voxel_to_node : np.ndarray
        Maps each voxel and direction index to a node ID (-1 if none).
    nodes_mask : 
        Binary mask of which voxels are assigned to graph tracking.
    affine : 
        Affine of the masks used for graph tracking. 
    peak_dirs :
        Peak directions of nodes.
    """
    np.savez(filename,
             csr_data=csr.data,
             csr_indices=csr.indices,
             csr_indptr=csr.indptr,
             csr_shape=csr.shape,
             node_to_voxel=node_to_voxel,
             voxel_to_node=voxel_to_node,
             nodes_mask=nodes_mask,
             affine=affine,
             peak_dirs=peak_dirs)


def load_graph(filename):
    """
    Load a sparse graph and its node mapping arrays from a single .npz file.
    Parameters
    ----------
    filename : str
        Path to the .npz file.
    Returns
    -------
    csr : scipy.sparse.csr_array
        Sparse adjacency matrix.
    node_to_voxel : np.ndarray
        Maps each node ID to [x, y, z, direction_index].
    voxel_to_node : np.ndarray
        Maps each voxel and direction index to a node ID (-1 if none).
    nodes_mask :
        Binary mask of which voxels are assigned to graph tracking. 
    affine : 
        Affine of the masks used for graph tracking. 
    peak_dirs :
        Peak directions of nodes.
    """

    f = np.load(filename)
    csr = csr_array((f["csr_data"], f["csr_indices"], f["csr_indptr"]),
                    shape=tuple(f["csr_shape"]))
    node_to_voxel = f["node_to_voxel"]
    voxel_to_node = f["voxel_to_node"]
    nodes_mask = f["nodes_mask"]
    affine = f["affine"]
    peak_dirs = f["peak_dirs"]

    return csr, node_to_voxel, voxel_to_node, nodes_mask, affine, peak_dirs