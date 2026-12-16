#! /usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build a graph for a given region using fODFs.
You should provide a label map and the label corresponding 
to the region where you want to build a graph.

Produces a sparse graph where every node can be connected to 
nodes in its 5x5x5 neighborhood. Lower weights between two nodes
means a higer diffusion probability, so that shortest path 
algorithms can produce plausible streamlines. 

>> scil_graph_build label_map.nii.gz 2 fodf.nii.gz output_graph.npz
"""

import argparse
import nibabel as nib
import numpy as np

from scilpy.graph.reconst import build_sparse_array
from scilpy.graph.filter import remove_orphan_nodes
from scilpy.graph.io import save_graph
from scilpy.io.utils import (assert_inputs_exist, assert_outputs_exist, 
                             add_sh_basis_args, parse_sh_basis_arg, 
                             add_overwrite_arg)
from scilpy.io.image import get_data_as_mask


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("in_nufo_map",
                   help="Input NUFO map. (.nii.gz file)")
    p.add_argument("in_nufo_label",
                   type=int,
                   help="Label corresponding to graph tracking on the NUFO map.")
    p.add_argument("in_fodfs",
                   help="Input fODFs image. (.nii.gz file)")
    p.add_argument("out_graph",
                   help="Output graph file name.")
    p.add_argument("--max_turn_angle", default=20.0, type=float, 
                   help="Maximum angle, in degrees, that is tolerate between the peak directions of two connected nodes.")
    p.add_argument("--wm_mask",
                   help="White matter mask. (.nii.gz file)")
    p.add_argument("--out_graph_mask",
                   help="Output graph mask file (.nii.gz file)")
    p.add_argument("--threshold", default=1e-6, type=float,
                   help="Cut all edge weights below a given threshold. Weights are between 0 and 1. [%(default)s]")
    p.add_argument('--sh_order_max', type=int, default=12,
                   help='Maximum SH order. [%(default)s]')

    add_sh_basis_args(p)
    add_overwrite_arg(p)

    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    sh_basis, is_legacy = parse_sh_basis_arg(args)
    inputs = [args.in_nufo_map, args.in_fodfs]
    assert_inputs_exist(parser, inputs)
    assert_outputs_exist(parser, args, args.out_graph)

    nufo_map = nib.load(args.in_nufo_map)

    fodfs = nib.load(args.in_fodfs)
    sh = fodfs.get_fdata()

    wm_mask = None
    if args.wm_mask:
        wm_mask = get_data_as_mask(nib.load(args.wm_mask))

    nodes_mask = (nufo_map.get_fdata() == args.in_nufo_label).astype(bool)
    affine = nufo_map.affine

    csr, node_to_voxel, voxel_to_node, peak_dirs = build_sparse_array(nodes_mask,
                                                                      sh,
                                                                      sh_basis=sh_basis,
                                                                      is_legacy=is_legacy,
                                                                      threshold=args.threshold,
                                                                      nufo_max=args.in_nufo_label,
                                                                      max_turn_deg=args.max_turn_angle,
                                                                      wm_mask=wm_mask)

    csr, node_to_voxel, voxel_to_node = remove_orphan_nodes(csr,
                                                            node_to_voxel,
                                                            voxel_to_node)

    save_graph(args.out_graph, csr, node_to_voxel,
               voxel_to_node, nodes_mask, affine, peak_dirs)

    if args.out_graph_mask is not None:
        nib.save(nib.Nifti1Image(nodes_mask.astype(np.uint8), affine),
                 args.out_graph_mask)


if __name__ == "__main__":
    main()