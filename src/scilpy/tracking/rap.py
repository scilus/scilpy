# -*- coding: utf-8 -*-

import logging
import numpy as np
import random

from scipy.ndimage import binary_dilation
from scipy.interpolate import splprep, splev, PchipInterpolator

from scilpy.graph.io import load_graph
from scilpy.graph.solve import solve_dijkstra_multiple_paths, path_is_valid
from scilpy.tracking.utils import TrackingDirection
from scilpy.graph.reconst import _get_lobe_id


class RAP:
    def __init__(self, rap_volume, propagator):
        """
        rap_volume: DataVolume
            Region-Adaptive Propagation tractography volume.
        propagator: ODFPropagator
            The propagator.
        """
        self.rap_volume = rap_volume
        self.propagator = propagator
        self._current_label = None
        self._total_steps = 0

    def is_in_rap_region(self, curr_pos, space, origin):
        return self.rap_volume.get_value_at_coordinate(
            *curr_pos, space=space, origin=origin) > 0

    def rap_multistep_propagate(self, line, prev_direction):
        """
        All child classes must implement this method. Must receive and return
        the parameters as defined here:


        Params
        ------
        line: list
            The beginning of the streamline

        Returns
        -------
        line: list
            The streamline extended with RAP in the RAP neighborhood.
        prev_direction: tuple
            The last direction (x, y, z).
        is_line_valid: bool
            If the line generated with RAP is valid.
        """
        raise NotImplementedError


class RAPContinue(RAP):
    """Dummy RAP class for tests. Goes straight"""

    def __init__(self, rap_volume, propagator, step_size):
        """
        Step size: float
            The step size inside the RAP mask. Could be different from the step
            size elsewhere. In voxel world.
        """
        super().__init__(rap_volume, propagator)
        self.step_size = step_size

    def rap_multistep_propagate(self, line, prev_direction):
        is_line_valid = True
        if len(line) > 3:
            pos = line[-2] + self.step_size * np.array(prev_direction)
            line[-1] = pos
            return line, prev_direction, is_line_valid
        return line, prev_direction, is_line_valid


class RAPSwitch(RAP):
    """RAP class that switches tracking parameters when inside the RAP mask/label."""

    def __init__(self, rap_volume, propagators: dict, hybrid_tracking=False):
        """
        Parameters
        ----------
        rap_volume : DataVolume
            Region-Adaptive Propagation mask.
        propagators : dict
            Dictionary of ODFPropagator instances keyed by label (str).
            If --in_odf is provided, contains {odf_path: propagator}
            as default. Additional propagators are keyed by their label,
            loaded from the 'filename' key in rap_policies.json.
        hybrid_tracking : bool
            True if we are using hybrid tracking (classical + graph tracking)
        """
        base_propagator = list(propagators.values())[
            0] if propagators else None
        super().__init__(rap_volume, base_propagator)
        self._propagators = propagators

        if self.propagator is not None:
            self._base = {
                'step_size': self.propagator.step_size,
                'theta': self.propagator.theta,
                'algo': getattr(self.propagator, 'algo', None),
                'tracking_neighbours': getattr(self.propagator,
                                               'tracking_neighbours', None)
            }
        else:
            self._base = {}

        if not hybrid_tracking:
            # Check if all labels in the volume are covered by the configuration
            unique_labels = np.unique(rap_volume.data)
            # Remove 0 (background) and convert to int
            unique_labels = [int(label)
                             for label in unique_labels if label > 0]

            if unique_labels:
                missing_labels = [label for label in unique_labels
                                  if str(label) not in self._propagators.keys()]
                if missing_labels:
                    logging.warning(
                        f"Labels {missing_labels} found in RAP volume but not in "
                        f"methods config. Base params will be used for these labels."
                    )

    def rap_multistep_propagate(self, line, prev_direction):
        """
        Propagate within the RAP region using modified parameters.

        Parameters
        ----------
        line : list
            The current streamline.
        prev_direction : np.ndarray
            The previous tracking direction.

        Returns
        -------
        line : list
            The extended streamline.
        prev_direction : np.ndarray
            The last direction.
        is_line_valid : bool
            Whether the line is valid.
        """
        # Switch to RAP parameters
        label = self._get_label(line[-1],
                                self.propagator.space,
                                self.propagator.origin)
        if label <= 0:
            return line, prev_direction, False

        # Logging debug when label changes        # Apply the parameters of the RAP labels
        if label != self._current_label:
            if self._current_label is not None:
                logging.debug(f"STEP[{self._total_steps}] label={self._current_label}"
                              f", algo={self.propagator.algo}"
                              f", theta (rad)={self.propagator.theta}"
                              f", vox step size={self.propagator.step_size}"
                              f" -> switching label to label {label}")
            self._current_label = label

        # Switch propagator based on label
        if str(label) in self._propagators:
            new_propagator = self._propagators[str(label)]
            if new_propagator is not self.propagator:
                new_propagator.line_rng_generator = self.propagator.line_rng_generator
                self.propagator = new_propagator
                logging.debug(f"RAP propagator switched to label {label}")
        else:
            new_propagator = self._propagators[self._propagators.keys()[0]]
            if new_propagator is not self.propagator:
                new_propagator.line_rng_generator = self.propagator.line_rng_generator
                self.propagator = new_propagator
                logging.debug(
                    f"RAP propagator switched to default label {self._propagators.keys()[0]}")

        # Perform propagation with new parameters
        new_pos, new_dir, is_direction_valid = self.propagator.propagate(
            line, prev_direction)

        # Add the new point to the line
        if is_direction_valid:
            line.append(new_pos)
            self._total_steps += 1
            return line, new_dir, True
        return line, prev_direction, False

    def _get_label(self, curr_pos, space, origin):
        """
        Receive label (int) at current position in RAP label volume.

        Parameters
        ----------
        curr_pos: np.ndarray
            This is the current 3D position of the streamline.

        space: Space
            Coordinate space (here Space.VOX.).

        origin: Origin
            Origin convention ('center').

        Returns
        -------
        int
            The integer label at current position.
        """
        v = self.rap_volume.get_value_at_coordinate(
            *curr_pos, space=space, origin=origin)
        try:
            return int(v)
        except Exception:
            return int(np.round(v))


class RAPHybrid(RAPSwitch):

    # This class could probably be fused with RAPSwitch eventually

    def __init__(self, rap_volume, propagators: dict):
        """
        Parameters
        ----------
        rap_volume : DataVolume
            Region-Adaptive Propagation mask.
        propagators : dict
            Dictionary of ODFPropagator instances or strings keyed by label (str).
            If --in_odf is provided, contains {odf_path: propagator}
            as default. Additional propagators are keyed by their label,
            loaded from the 'filename' key in rap_policies.json.
        """

        # Graph entries are stored as strings in the propagators dict
        # (ex. "graph.npz") while ODF propagators are stored as
        # ODFPropagator instances
        graph_entries = {k: v for k, v in propagators.items()
                         if isinstance(v, str)}
        odf_propagators = {k: v for k, v in propagators.items()
                           if k not in graph_entries}

        super().__init__(rap_volume, odf_propagators, hybrid_tracking=True)

        # Right now we assume that only one graph is provided.
        # Multiple regions can have a graph label, as long as all
        # regions are associated to the same graph file.

        self.graph_labels = {int(k) for k in graph_entries}
        graph_file = next(iter(graph_entries.values()))

        self.csr, self.node_to_voxel, self.voxel_to_node, self.nodes_mask, affine, self.peak_dirs = load_graph(
            graph_file)

        self.exit_mask = self._get_exit_mask()
        self.perimeter_mask = self._get_perimeter_mask()

        # Maps every node to its valid (voxel) paths and their corresponding endpoints,
        # as well as the path's strength
        self.valid_paths_voxel = {}
        self.valid_endpoints = {}
        self.valid_paths_strength = {}

        self._get_max_support()
        self._precompute_valid_paths()

        self.exit_cone_angle = np.radians(85)
        self.first_step_angle = np.radians(60)

    def rap_multistep_propagate(self, line, prev_direction):
        """
        Switches to graph tracking if in a graph region, delegates to 
        RAPSwitch if not in a graph region. 

        Parameters
        ----------
        line : list
            The current streamline.
        prev_direction : np.ndarray
            The previous tracking direction.

        Returns
        -------
        line : list
            The extended streamline.
        prev_direction : np.ndarray
            The last direction.
        is_line_valid : bool
            Whether the line is valid.
        """
        label = self._get_label(line[-1], self.propagator.space,
                                self.propagator.origin)
        if label in self.graph_labels:
            return self._graph_step(line, prev_direction)
        return super().rap_multistep_propagate(line, prev_direction)

    def _graph_step(self, line, prev_direction):
        """
        Finds the shortest valid paths starting from a graph node to anywhere in the exit mask.
        Randomly chooses one path. Paths with greater paths strenghts are more likely to be 
        selected. 

        Parameters
        ----------
        line : list
            The current streamline.
        prev_direction : np.ndarray
            The previous tracking direction.

        Returns
        -------
        line : list
            The extended streamline.
        prev_direction : np.ndarray
            The last direction.
        is_line_valid : bool
            Whether the line is valid.
        """
        pos = line[-1]
        pos_round = np.round(pos).astype(int)
        diff_pos = pos - pos_round

        peak_dirs_at_pos = self.peak_dirs[tuple(pos_round)]

        # Get most likely node in the voxel depending on where we come from
        max_dot = 0
        max_idx = 0
        for i, peak_dir in enumerate(peak_dirs_at_pos):
            dir_norm = np.linalg.norm(peak_dir, axis=-1, keepdims=True)
            if dir_norm < 1e-6:
                continue
            peak_dir = peak_dir / dir_norm
            dot = np.dot(peak_dir, prev_direction)
            if abs(dot) > max_dot:
                max_dot = abs(dot)
                max_idx = i
                is_up = dot >= 0

        node_idx = 2 * max_idx + (0 if is_up else 1)
        start_node = self.voxel_to_node[pos_round[0],
                                        pos_round[1], pos_round[2], node_idx]

        if start_node < 0:
            return line, prev_direction, False

        candidate_paths = self.valid_paths_voxel[start_node]
        candidate_endpoints = self.valid_endpoints[start_node]
        path_strengths = self.valid_paths_strength[start_node]

        if len(candidate_paths) == 0:
            return line, prev_direction, False

        # Reject paths where the angle between the first step and prev_direction is too big
        first_step_dir = [p[1] - p[0] for p in candidate_paths]
        first_step_dir /= np.linalg.norm(first_step_dir, axis=1, keepdims=True)
        prev_dir_norm = prev_direction / np.linalg.norm(prev_direction)
        angle_first_step = np.arccos(
            np.clip(np.dot(first_step_dir, prev_dir_norm), -1, 1))

        keep = np.abs(angle_first_step) < self.first_step_angle
        candidate_paths = [p for p, k in zip(candidate_paths, keep) if k]
        candidate_endpoints = [e for e, k in zip(
            candidate_endpoints, keep) if k]
        path_strengths = [e for e, k in zip(path_strengths, keep) if k]

        if len(candidate_paths) == 0:
            return line, prev_direction, False

        path_strengths /= np.sum(path_strengths)

        # Randomly select a remaining path and it's corresponding endpoint
        rng = self.propagator.line_rng_generator
        chosen_idx = rng.choice(len(candidate_paths), p=path_strengths)
        chosen_path = candidate_paths[chosen_idx]
        chosen_endpoint = candidate_endpoints[chosen_idx]

        lobe_id, orientation = _get_lobe_id(chosen_endpoint[3])

        endpoint_dir = orientation * \
            self.peak_dirs[chosen_endpoint[0],
                           chosen_endpoint[1], chosen_endpoint[2], lobe_id]
        endpoint_dir = endpoint_dir / \
            np.linalg.norm(endpoint_dir, axis=-1, keepdims=True)

        # Endpoint directions needs to be of type TrackingDirection
        ind = self.propagator.sphere.find_closest(endpoint_dir)
        new_dir = TrackingDirection(self.propagator.sphere.vertices[ind], ind)

        corrected_path = self._correct_path(chosen_path, diff_pos)

        line.extend(corrected_path[1:])

        return line, new_dir, True

    def _get_exit_mask(self):
        """Creates a mask of all possible exits for the graph regions"""
        footprint = np.ones((5, 5, 5), dtype=bool)
        expanded_mask = binary_dilation(self.nodes_mask, structure=footprint)
        exit_mask = expanded_mask & ~self.nodes_mask
        return exit_mask

    def _get_perimeter_mask(self):
        """Creates a mask of all possible entries for the graph regions"""
        footprint = np.ones((3, 3, 3), dtype=bool)
        exit_dilated = binary_dilation(self.exit_mask, structure=footprint)
        perimeter_mask = exit_dilated & self.nodes_mask
        return perimeter_mask

    def _precompute_valid_paths(self):
        """        
        Computes all valid paths starting from every node in the perimeter mask to every
        node in the exit mask. Keeps at most the 40 "best" paths. 
        Paths are represented as lists of voxels.

        Each path is associated to an endpoint (voxel + direction index), and a path
        strength (float).
        """
        for voxel in np.argwhere(self.perimeter_mask):
            for node in self.voxel_to_node[tuple(voxel)]:
                if node < 0:
                    continue
                paths = solve_dijkstra_multiple_paths(self.csr, self.node_to_voxel,
                                                      self.voxel_to_node, self.nodes_mask,
                                                      start_node=node,
                                                      exit_mask=self.exit_mask,
                                                      nb_paths=40)

                candidate_paths = []
                candidate_endpoints = []
                path_strengths = []
                for path_node in paths:
                    if path_node is None:
                        continue
                    path_voxel_with_dir_index = [
                        self.node_to_voxel[p] for p in path_node]
                    path_voxel = [p[:3] for p in path_voxel_with_dir_index]
                    if path_is_valid(path_voxel):
                        candidate_paths.append(
                            np.array(self._interpolate_path(path_voxel), dtype=np.float32))
                        candidate_endpoints.append(
                            path_voxel_with_dir_index[-1])
                        path_strengths.append(
                            self._compute_path_strength(path_node))

                self.valid_paths_voxel[node] = candidate_paths
                self.valid_endpoints[node] = candidate_endpoints
                self.valid_paths_strength[node] = path_strengths

    def _correct_path(self, path_voxel, diff):
        """
        Modifies the positions of all points in a path according to 
        the distance between the streamline's last point before entering the graph 
        region and the streamline's first point in the graph region. 
        Parameters
        ----------
        path_voxel: np.ndarray
            The path, represented as a list of voxels. 
        Returns
        -------
        new_path : np.ndarray
            The path, represented as a list of voxels, with corrected positions. 
        """
        # This needs to be improved
        # This can make streamlines exit the wm mask
        new_path = [point + diff for point in path_voxel]
        return new_path

    def _interpolate_path(self, path_voxel, samples_per_voxel=20, end_blend_length=3.0):
        """
        Turn a voxel path into a smooth, densely sampled curve.

        The curve is a PCHIP interpolation in the middle and a linear
        interpolation near both ends, blended with a smoothstep over
        `end_blend_length`. This keeps the ends aligned with the first and last
        segments of the path, where PCHIP's one-sided slopes can bend.

        Parameters
        ----------
        path_voxel : np.ndarray
            The path, represented as a list of voxels.
        samples_per_voxel : float, optional
            Number of output samples per unit of path length.
        end_blend_length : float, optional
            Distance (in voxels) from each end over which the curve goes from
            linear to smooth.

        Returns
        -------
        blended_curve : np.ndarray
            Coordinates of the interpolated curve.
        """
        path_points = np.asarray(path_voxel, dtype=float)

        if len(path_points) < 2:
            return path_points.copy()

        # Arc length: distance travelled from the start of the path
        segment_lengths = np.linalg.norm(np.diff(path_points, axis=0), axis=1)
        arc_length = np.concatenate([[0.0], np.cumsum(segment_lengths)])
        total_length = arc_length[-1]

        # Sample positions spaced evenly along the path
        n_samples = max(2, int(np.ceil(total_length * samples_per_voxel)) + 1)
        sample_positions = np.linspace(0.0, total_length, n_samples)

        # Two interpolations evaluated at the same positions
        smooth_curve = PchipInterpolator(
            arc_length, path_points, axis=0)(sample_positions)
        linear_curve = np.column_stack([
            np.interp(sample_positions, arc_length, path_points[:, axis])
            for axis in range(3)
        ])

        # Blending weight: 0 at both ends, 1 beyond the end_blend distance
        effective_end_blend = min(end_blend_length, total_length / 2)
        distance_to_nearest_end = np.minimum(sample_positions,
                                             total_length - sample_positions)
        smooth_weight = np.clip(
            distance_to_nearest_end / effective_end_blend, 0.0, 1.0)
        smooth_weight = smooth_weight**2 * \
            (3.0 - 2.0 * smooth_weight)  # smoothstep
        smooth_weight = smooth_weight[:, None]

        blended_curve = smooth_weight * smooth_curve + \
            (1.0 - smooth_weight) * linear_curve
        return blended_curve

    def _get_max_support(self):
        """
        Return the largest raw support (length / cost) over all edges.

        The CSR stores cost = length / (pmat * pdiff * C), so length / cost
        = pmat * pdiff * C. Dividing by this maximum removes the unknown
        constant C and maps every edge's support to (0, 1].
        """
        edges = self.csr.tocoo()
        voxel_coords = self.node_to_voxel[:, :3]
        edge_lengths = np.linalg.norm(
            voxel_coords[edges.row] - voxel_coords[edges.col], axis=1
        )
        self.max_support = float(np.max(edge_lengths / edges.data))

    def _compute_path_strength(self, path_node, tau=0.3):
        """
        Computes the strength of a path between 0 and 1. A greater value
        means a better path. 

        Parameters
        ----------
        path_node : np.array
            The path, represented as a list of nodes. 
        tau : float, optional
            Temperature. A smaller value means a more deterministic choice. 

        Returns
        -------
        strength : float
            Strength of a path. 
        """

        path_node = np.asarray(path_node)
        from_nodes = path_node[:-1]
        to_nodes = path_node[1:]

        # Length of each step
        voxel_coords = self.node_to_voxel[:, :3]
        step_lengths = np.linalg.norm(
            voxel_coords[to_nodes] - voxel_coords[from_nodes], axis=1
        )

        # Support of each edge, between 0 and 1
        edge_costs = np.asarray(self.csr[from_nodes, to_nodes]).ravel()
        edge_supports = (step_lengths / edge_costs) / self.max_support
        edge_supports = np.maximum(edge_supports, 1e-12)

        path_cost = np.sum(step_lengths * -np.log(edge_supports))
        exponent = min(path_cost / tau, 700.0)
        return float(np.exp(-exponent))
