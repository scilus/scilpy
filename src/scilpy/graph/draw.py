import traceback

import numpy as np
from scipy.sparse import csr_array
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.widgets import CheckButtons, RadioButtons, Slider


# axis name -> (index of the depth axis, indices of the displayed plane, labels)
_AXES = {'sagittal': (0, (1, 2), ('y', 'z')),
         'coronal': (1, (0, 2), ('x', 'z')),
         'axial': (2, (0, 1), ('x', 'y'))}

_EDGE_CMAP = LinearSegmentedColormap.from_list("dark_gray",
                                               ["#111111", "#F6F6F6"])
_HEAT_CMAP = LinearSegmentedColormap.from_list(
    "heatmap", ["#4D0000", "#870000", "#C84300", "#FFC800", "#FBF382"])

# Maximum distance (in voxels) between a click and a node to select it
_CLICK_RADIUS = 0.6


def show_graph_2d(csr, node_to_voxel, output_name, path_node=None,
                  save_only=False, axis='axial', heatmap=False,
                  paths_node=None, slice_idx=None, slab=0,
                  node_offset=0.2, background=None, path_solver=None,
                  start_voxel=None, start_dir=None):
    """
    Show a graph built with fODFs on a 2D slice, optionally with the
    shortest path (single line) or several shortest paths (heatmap).

    The figure is first saved to output_name. Unless save_only is True,
    an interactive window is then opened where the axis, the slice and
    the slab thickness can be changed (widgets, or up/down arrow keys to
    move through slices). If path_solver is given, clicking on a node
    computes and shows the path(s) starting from that node, and the
    'n' key switches to the next node (direction) of the same voxel.

    Parameters
    ----------
    csr : scipy.sparse.csr_array
        Sparse adjacency matrix (edge costs).
    node_to_voxel : np.ndarray, shape (n_nodes, 4)
        Maps node ID to [x, y, z, direction_index].
    output_name : str
        Output image file name.
    path_node : list of int, optional
        A single path (list of node IDs), drawn as a red line. Ignored if
        path_solver and start_voxel are given.
    save_only : bool, optional
        If True, only save the figure, without opening a window.
    axis : {'axial', 'coronal', 'sagittal'}, optional
        Orientation of the slice.
    heatmap : bool, optional
        If True, paths are drawn as a heatmap (several paths) instead of
        a single red line.
    paths_node : list of list of int, optional
        Several paths, sorted from best to worst (as returned by
        solve_dijkstra_multiple_paths). Ignored if path_solver and
        start_voxel are given.
    slice_idx : int or None, optional
        Index of the slice to show. If None, all slices are projected
        onto the same plane.
    slab : int, optional
        Half-thickness of the slab around slice_idx, in voxels. An edge is
        shown if its source node is in [slice_idx - slab, slice_idx + slab].
        Its target is projected onto the plane.
    node_offset : float, optional
        Nodes of the same voxel are spread on a small circle of this
        radius (in voxels), one position per direction index, so they
        don't overlap. Use 0 to put them all at the voxel center.
    background : np.ndarray of shape (X, Y, Z), optional
        Volume shown in gray under the graph (ex: nodes_mask, FA, WM map).
    path_solver : callable, optional
        Function taking a start node ID and returning a single path
        (list of node IDs) if heatmap is False, or a list of paths if
        heatmap is True. Ex:
        lambda n: solve_dijkstra_single_path(csr, node_to_voxel,
                                             voxel_to_node, nodes_mask,
                                             start_node=n)
    start_voxel : tuple of 3 int, optional
        Voxel (x, y, z) from which the path(s) start. Needs path_solver.
    start_dir : int, optional
        Direction index of the start node in start_voxel. If None, the
        first node of the voxel that has outgoing edges is used.

    Returns
    -------
    viewer : _GraphViewer or None
        The interactive viewer, or None if save_only is True.
    """
    if start_voxel is not None and path_solver is None:
        raise ValueError("start_voxel needs a path_solver.")

    # Same data for the saved figure and the interactive window
    graph = _GraphData(csr, node_to_voxel, node_offset)
    start_node = None
    if start_voxel is not None:
        start_node = graph.node_from_voxel(start_voxel, start_dir)
        paths = _solve_paths(path_solver, start_node, heatmap)
    elif heatmap:
        paths = paths_node
    else:
        paths = path_node

    viewer_kwargs = dict(heatmap=heatmap, background=background,
                         path_solver=path_solver)

    # 1) Static figure, saved to disk
    fig = plt.figure(figsize=(11, 10))
    viewer = _GraphViewer(fig, graph, interactive=False, **viewer_kwargs)
    viewer.set_paths(paths, start_node)
    viewer.draw(axis, slice_idx, slab)
    fig.savefig(output_name, dpi=150)
    plt.close(fig)

    if save_only:
        return None

    # 2) Interactive window
    fig = plt.figure(figsize=(12, 10))
    viewer = _GraphViewer(fig, graph, interactive=True, **viewer_kwargs)
    viewer.set_paths(paths, start_node)
    viewer.add_widgets(axis, slice_idx, slab)
    plt.show()
    return viewer


def _solve_paths(path_solver, start_node, heatmap):
    """
    Run the path solver from start_node. Returns None if it fails, so the
    viewer keeps working.
    """
    try:
        return path_solver(int(start_node))
    except Exception:
        traceback.print_exc()
        return None


class _GraphData:
    """Graph arrays shared by the saved figure and the interactive one."""

    def __init__(self, csr, node_to_voxel, node_offset=0.2):
        n = csr.shape[0]
        coo = csr.tocoo()
        rows = np.asarray(coo.row, dtype=int)
        cols = np.asarray(coo.col, dtype=int)
        costs = np.asarray(coo.data, dtype=float)

        # Low-cost edges (the best ones) are drawn last, on top
        order = np.argsort(-costs, kind="stable")
        self.rows, self.cols, self.costs = rows[order], cols[order], costs[order]

        self.vox = np.asarray(node_to_voxel[:n, :3], dtype=int)
        self.dirs = np.asarray(node_to_voxel[:n, 3], dtype=int)
        n_dirs = max(int(self.dirs.max()) + 1, 1) if n > 0 else 1
        angle = 2 * np.pi * self.dirs / n_dirs
        self.offset = node_offset * np.column_stack([np.cos(angle),
                                                     np.sin(angle)])

        self.connected = np.zeros(n, dtype=bool)
        self.connected[self.rows] = True
        self.connected[self.cols] = True
        # Nodes from which a path can start
        self.has_out = np.zeros(n, dtype=bool)
        self.has_out[self.rows] = True

        # Edge colors / widths (global normalization, so it stays the
        # same when the slice changes)
        if self.costs.size:
            self.edge_norm = Normalize(vmin=self.costs.min(),
                                       vmax=self.costs.max())
        else:
            self.edge_norm = Normalize(vmin=0, vmax=1)
        nc = np.asarray(np.ma.filled(self.edge_norm(self.costs), 0),
                        dtype=float)
        self.edge_colors = _EDGE_CMAP(np.clip(nc + 0.1, 0, 1))
        self.edge_widths = 0.5 + 2.5 * nc

    def pos(self, axis):
        plane = list(_AXES[axis][1])
        return self.vox[:, plane].astype(float) + self.offset

    def depth(self, axis):
        return self.vox[:, _AXES[axis][0]]

    def voxel_nodes(self, voxel):
        """Node IDs of a voxel that have outgoing edges."""
        voxel = np.asarray(voxel, dtype=int)
        return np.flatnonzero((self.vox == voxel).all(axis=1) & self.has_out)

    def node_from_voxel(self, voxel, direction=None):
        """
        Node ID of a voxel. If direction is None, the first node of the
        voxel with outgoing edges is returned.
        """
        nodes = self.voxel_nodes(voxel)
        if direction is not None:
            nodes = nodes[self.dirs[nodes] == direction]
        if nodes.size == 0:
            msg = f"No node with outgoing edges in voxel {tuple(voxel)}"
            if direction is not None:
                msg += f" with direction index {direction}"
            raise ValueError(msg + ".")
        return int(nodes[0])


class _GraphViewer:
    """Draws the graph on a matplotlib figure and handles the widgets."""

    def __init__(self, fig, graph, heatmap=False, background=None,
                 path_solver=None, interactive=False):
        self.fig = fig
        self.g = graph
        self.heatmap = bool(heatmap)
        self.background = background
        self.path_solver = path_solver
        self.interactive = interactive
        self.paths = []
        self.start_node = None
        self.status = None

        # Layout
        left = 0.22 if interactive else 0.07
        bottom = 0.14 if interactive else 0.06
        width = 0.88 - left - (0.17 if self.heatmap else 0.09)
        self.ax = fig.add_axes([left, bottom, width, 0.86 - bottom])
        cax = fig.add_axes([left + width + 0.02, bottom + 0.1, 0.02, 0.5])
        sm = cm.ScalarMappable(cmap=_EDGE_CMAP, norm=graph.edge_norm)
        sm.set_array([])
        fig.colorbar(sm, cax=cax, label="Edge cost")

        self.rank_sm = self.rank_cb = None
        if self.heatmap:
            cax2 = fig.add_axes([left + width + 0.10, bottom + 0.1, 0.02, 0.5])
            self.rank_sm = cm.ScalarMappable(cmap=_HEAT_CMAP.reversed(),
                                             norm=Normalize(vmin=1, vmax=2))
            self.rank_sm.set_array([])
            self.rank_cb = fig.colorbar(self.rank_sm, cax=cax2,
                                        label="Path rank (1 = best)")

    # -- paths ------------------------------------------------------------
    def set_paths(self, paths, start_node=None):
        """Set the path (or list of paths if heatmap) to draw."""
        self.start_node = start_node
        if paths is None:
            self.paths = []
        elif self.heatmap:
            self.paths = [np.asarray(p, dtype=int) for p in paths
                          if p is not None and len(p) > 1]
        else:
            self.paths = [np.asarray(paths, dtype=int)] if len(paths) > 1 \
                else []

        if self.rank_cb is not None:
            self.rank_sm.set_norm(Normalize(vmin=1,
                                            vmax=max(len(self.paths), 2)))
            self.rank_cb.update_normal(self.rank_sm)

        if start_node is not None and not self.paths:
            self.status = "no path found"
        else:
            self.status = None

    def compute_paths(self, start_node):
        """Run the path solver from start_node and update the paths."""
        self.start_node = start_node
        self.status = "computing..."
        self._redraw()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        paths = _solve_paths(self.path_solver, start_node, self.heatmap)
        self.set_paths(paths, start_node)
        self._redraw()

    # -- drawing ----------------------------------------------------------
    def draw(self, axis='axial', slice_idx=None, slab=0):
        ax = self.ax
        g = self.g
        ax.clear()
        pos = g.pos(axis)
        depth = g.depth(axis)
        labels = _AXES[axis][2]

        if slice_idx is None:
            in_slab = np.ones(len(depth), dtype=bool)
        else:
            in_slab = np.abs(depth - slice_idx) <= slab
        self.in_slab = in_slab
        self.cur_pos = pos

        # Background
        if self.background is not None:
            bg = np.asarray(self.background, dtype=float)
            d = _AXES[axis][0]
            if slice_idx is None:
                img = bg.max(axis=d)
            else:
                img = np.take(bg, int(np.clip(slice_idx, 0,
                                              bg.shape[d] - 1)), axis=d)
            ax.imshow(img.T, origin="lower", cmap="gray", alpha=0.5,
                      zorder=0, interpolation="nearest")

        # Edges
        m = in_slab[g.rows]
        if m.any():
            segs = np.stack([pos[g.rows[m]], pos[g.cols[m]]], axis=1)
            ax.add_collection(LineCollection(segs,
                                             colors=g.edge_colors[m],
                                             linewidths=g.edge_widths[m],
                                             zorder=1))

        # Nodes
        nm = g.connected & in_slab
        ax.scatter(pos[nm, 0], pos[nm, 1], s=20, c="steelblue", zorder=2,
                   linewidths=0)

        # Paths
        if self.heatmap:
            self._draw_heatmap(pos, in_slab)
        elif self.paths:
            self._draw_path(self.paths[0], pos, in_slab)

        # Start node
        if self.start_node is not None:
            p = pos[self.start_node]
            ax.scatter([p[0]], [p[1]], s=160, c="limegreen", marker="o",
                       edgecolors="black", linewidths=1.2, zorder=6,
                       alpha=1.0 if in_slab[self.start_node] else 0.4)

        # Fixed limits (they don't move when the slice changes)
        allpos = pos[g.connected] if g.connected.any() else pos
        if len(allpos):
            ax.set_xlim(allpos[:, 0].min() - 1, allpos[:, 0].max() + 1)
            ax.set_ylim(allpos[:, 1].min() - 1, allpos[:, 1].max() + 1)
        ax.set_aspect("equal")
        ax.set_xlabel(labels[0])
        ax.set_ylabel(labels[1])
        ax.set_title(self._title(axis, slice_idx, slab))
        self.fig.canvas.draw_idle()

    def _title(self, axis, slice_idx, slab):
        if slice_idx is None:
            title = f"{axis} — all slices (projection)"
        elif slab > 0:
            title = f"{axis} — slice {slice_idx} ± {slab}"
        else:
            title = f"{axis} — slice {slice_idx}"
        if self.start_node is not None:
            x, y, z = self.g.vox[self.start_node]
            d = self.g.dirs[self.start_node]
            title += f"\nstart: voxel ({x}, {y}, {z}), direction {d}"
            if self.heatmap and self.paths:
                title += f", {len(self.paths)} paths"
        if self.status:
            title += f" — {self.status}"
        return title

    @staticmethod
    def _path_segments(path, pos, in_slab):
        segs = np.stack([pos[path[:-1]], pos[path[1:]]], axis=1)
        inside = in_slab[path[:-1]] & in_slab[path[1:]]
        return segs, inside

    def _draw_path(self, path, pos, in_slab):
        ax = self.ax
        segs, inside = self._path_segments(path, pos, in_slab)
        # Part of the path outside the slab: transparent dashed line
        if (~inside).any():
            ax.add_collection(LineCollection(segs[~inside], colors="red",
                                             linewidths=2, linestyles="--",
                                             alpha=0.35, zorder=3))
        if inside.any():
            ax.add_collection(LineCollection(segs[inside], colors="red",
                                             linewidths=3, zorder=4))
        ends = pos[[path[0], path[-1]]]
        ax.scatter(ends[:, 0], ends[:, 1], s=80, c="red", zorder=5,
                   edgecolors="white", linewidths=0.8)

    def _draw_heatmap(self, pos, in_slab):
        ax = self.ax
        n = len(self.paths)
        # From worst to best: the best path is drawn on top
        for i, path in enumerate(self.paths[::-1]):
            color = np.array(_HEAT_CMAP(i / max(n - 1, 1)))
            segs, inside = self._path_segments(path, pos, in_slab)
            if (~inside).any():
                ax.add_collection(LineCollection(segs[~inside],
                                                 colors=[color],
                                                 linewidths=2, alpha=0.25,
                                                 zorder=3))
            if inside.any():
                ax.add_collection(LineCollection(segs[inside],
                                                 colors=[color],
                                                 linewidths=5, alpha=0.8,
                                                 zorder=4))

    # -- interactivity ----------------------------------------------------
    def slice_range(self, axis):
        depth = self.g.depth(axis)[self.g.connected]
        if depth.size == 0:
            return 0, 0
        return int(depth.min()), int(depth.max())

    def add_widgets(self, axis='axial', slice_idx=None, slab=0):
        fig = self.fig
        self.axis = axis
        self.slab = int(slab)
        self.all_slices = slice_idx is None
        lo, hi = self.slice_range(axis)
        self.slice_idx = int(np.clip((lo + hi) // 2 if slice_idx is None
                                     else slice_idx, lo, hi))

        # Axis selection
        ax_radio = fig.add_axes([0.02, 0.70, 0.14, 0.15])
        ax_radio.set_title("Axis", fontsize=10)
        names = ['axial', 'coronal', 'sagittal']
        self.radio = RadioButtons(ax_radio, names, active=names.index(axis))
        self.radio.on_clicked(self._on_axis)

        # Projection of all slices
        ax_check = fig.add_axes([0.02, 0.60, 0.14, 0.06])
        self.check = CheckButtons(ax_check, ["All slices"],
                                  [self.all_slices])
        self.check.on_clicked(self._on_all)

        # Slice
        ax_slice = fig.add_axes([0.25, 0.06, 0.5, 0.03])
        self.slider = Slider(ax_slice, "Slice", lo, max(hi, lo + 1),
                             valinit=self.slice_idx, valstep=1)
        self.slider.on_changed(self._on_slice)

        # Slab thickness
        ax_slab = fig.add_axes([0.25, 0.02, 0.5, 0.03])
        self.slab_slider = Slider(ax_slab, "Slab ±", 0, 5,
                                  valinit=self.slab, valstep=1)
        self.slab_slider.on_changed(self._on_slab)

        help_text = "Up / Down arrows:\nchange slice"
        if self.path_solver is not None:
            help_text += ("\n\nClick on a node:\nstart the path(s)"
                          "\nfrom this node\n\nn: next direction\n"
                          "of the start voxel")
        fig.text(0.02, 0.30, help_text, fontsize=9, va="bottom")
        fig.canvas.mpl_connect("key_press_event", self._on_key)
        fig.canvas.mpl_connect("button_press_event", self._on_click)
        self._redraw()

    def _redraw(self):
        if not hasattr(self, "axis"):
            return
        self.draw(self.axis, None if self.all_slices else self.slice_idx,
                  self.slab)

    def _on_axis(self, label):
        self.axis = label
        lo, hi = self.slice_range(label)
        hi = max(hi, lo + 1)
        self.slider.valmin, self.slider.valmax = lo, hi
        self.slider.ax.set_xlim(lo, hi)
        # Go to the slice of the start node if there is one
        if self.start_node is not None:
            new = int(self.g.depth(label)[self.start_node])
        else:
            new = (lo + hi) // 2
        self.slice_idx = new
        self.slider.eventson = False
        self.slider.set_val(new)
        self.slider.eventson = True
        self._redraw()

    def _on_all(self, _label):
        self.all_slices = self.check.get_status()[0]
        self._redraw()

    def _on_slice(self, val):
        self.slice_idx = int(val)
        if self.all_slices:
            # Moving the slice turns off the projection
            self.check.set_active(0)  # calls _on_all -> redraw
        else:
            self._redraw()

    def _on_slab(self, val):
        self.slab = int(val)
        if not self.all_slices:
            self._redraw()

    def _on_key(self, event):
        if event.key in ("up", "down"):
            step = 1 if event.key == "up" else -1
            new = int(np.clip(self.slice_idx + step, self.slider.valmin,
                              self.slider.valmax))
            self.slider.set_val(new)
        elif event.key == "n" and self.path_solver is not None \
                and self.start_node is not None:
            # Next node (direction) of the same voxel
            nodes = self.g.voxel_nodes(self.g.vox[self.start_node])
            if nodes.size > 1:
                i = int(np.flatnonzero(nodes == self.start_node)[0]) \
                    if self.start_node in nodes else -1
                self.compute_paths(int(nodes[(i + 1) % nodes.size]))

    def _on_click(self, event):
        if self.path_solver is None or event.inaxes is not self.ax \
                or event.button != 1 or event.xdata is None:
            return
        # Ignore clicks while zooming or panning with the toolbar
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if toolbar is not None and getattr(toolbar, "mode", ""):
            return

        # Nearest node of the displayed slab that can start a path
        candidates = np.flatnonzero(self.in_slab & self.g.has_out)
        if candidates.size == 0:
            return
        d = np.hypot(self.cur_pos[candidates, 0] - event.xdata,
                     self.cur_pos[candidates, 1] - event.ydata)
        best = int(np.argmin(d))
        if d[best] > _CLICK_RADIUS:
            return
        self.compute_paths(int(candidates[best]))