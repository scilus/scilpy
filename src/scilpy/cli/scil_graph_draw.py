#! /usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tool to visualize the graph constructed with
diffusion data (white matter mask and fodf peaks).

For the shortest_path and heatmap options, the starting point is chosen
with --start_voxel (and optionally --start_dir). In the interactive window
(without --save_only), you can also click on a node to compute the
path(s) from this node, and press 'n' to switch to the next direction
(node) of the start voxel.

By default, all slices are projected onto the same plane. Use --slice
(and --slab) to show a single slice, or change it in the interactive
window.
"""

import argparse
import os

from scilpy.graph.draw import show_graph_2d
from scilpy.graph.io import load_graph
from scilpy.graph.solve import (solve_dijkstra_single_path,
                                solve_dijkstra_multiple_paths)
from scilpy.io.utils import (assert_inputs_exist, assert_outputs_exist,
                             add_overwrite_arg)


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("in_graph",
                   help="Graph file (npz file)")
    p.add_argument("out_image",
                   help="Output image file name (png file)")
    p.add_argument("--fig_type", choices=['graph', 'shortest_path', 'heatmap'],
                   default='graph',
                   help="Type of figure you want to draw. [%(default)s]")
    p.add_argument('--axis_name', choices=['sagittal', 'coronal', 'axial'],
                   default='axial',
                   help='Axis to draw. [%(default)s]')
    p.add_argument('--slice', type=int, default=None,
                   help='Index of the slice to draw. If not given, all slices\n'
                        'are projected onto the same plane.')
    p.add_argument('--slab', type=int, default=0,
                   help='Half-thickness of the slab around the slice, in voxels.\n'
                        '[%(default)s]')
    p.add_argument('--start_voxel', type=int, nargs=3, metavar=('X', 'Y', 'Z'),
                   help='Voxel from which the path(s) start. Used with\n'
                        'shortest_path and heatmap. Required with --save_only.')
    p.add_argument('--start_dir', type=int, default=None,
                   help='Direction index of the start node in --start_voxel.\n'
                        'If not given, the first node of the voxel with\n'
                        'outgoing edges is used.')
    p.add_argument('--nb_paths', type=int, default=100,
                   help='Number of paths drawn in the heatmap. [%(default)s]')
    p.add_argument(
        "--save_only",
        help="Save only the figure without displaying it",
        action="store_true",
    )

    add_overwrite_arg(p)

    return p


def main():
    parser = _build_arg_parser()
    args = parser.parse_args()
    output_name = os.path.basename(args.out_image)

    assert_inputs_exist(parser, [args.in_graph])
    assert_outputs_exist(parser, args, args.out_image)

    if args.fig_type != 'graph' and args.save_only \
            and args.start_voxel is None:
        parser.error("--start_voxel is required with --save_only for "
                     "the shortest_path and heatmap figures.")

    csr, node_to_voxel, voxel_to_node, nodes_mask, _, _ = load_graph(
        args.in_graph)

    # Function computing the path(s) from a start node. It is called with
    # --start_voxel, and again each time a node is clicked in the window.
    path_solver = None
    if args.fig_type == 'shortest_path':
        def path_solver(start_node):
            return solve_dijkstra_single_path(
                csr, node_to_voxel, voxel_to_node, nodes_mask,
                start_node=start_node)
    elif args.fig_type == 'heatmap':
        def path_solver(start_node):
            return solve_dijkstra_multiple_paths(
                csr, node_to_voxel, voxel_to_node, nodes_mask,
                start_node=start_node, nb_paths=args.nb_paths)

    show_graph_2d(csr, node_to_voxel, output_name=output_name,
                  save_only=args.save_only, axis=args.axis_name,
                  heatmap=args.fig_type == 'heatmap',
                  slice_idx=args.slice, slab=args.slab,
                  background=nodes_mask, path_solver=path_solver,
                  start_voxel=args.start_voxel, start_dir=args.start_dir)

    print("Graph saved as " + str(output_name))


if __name__ == "__main__":
    main()