import os
import sys
import numpy as np
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
    QTreeView, QTableWidget, QTableWidgetItem, QTextEdit, QPushButton,
    QLabel, QFileDialog, QMessageBox, QTabWidget, QFormLayout, QLineEdit,
    QHeaderView, QComboBox, QCheckBox, QGroupBox, QFrame, QMenu, QSlider, QAction
)
from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel, QStandardItem, QColor, QCursor
from mpl_toolkits.mplot3d import proj3d as _proj3d

# Matplotlib embedding
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.cm as cm
import matplotlib.colors as mcolors

from steeljoint.domain.exceptions import SteelJointError
from steeljoint.domain.project import ConnectionProject
from steeljoint.io.project_io import ProjectIO
from steeljoint.cbfem.model_builder import CBFEMBuilder, AnalysisModel
from steeljoint.qa.diagnostics import ConnectionDiagnostics
from steeljoint.fem.assembler import FEMAssembler
from steeljoint.fem.solver_linear import LinearStaticSolver
from steeljoint.fem.postprocess import FEMPostProcessor
from steeljoint.cbfem.checks import CBFEMCheckRunner
from steeljoint.cbfem.design_summary import DesignSummaryAggregator
from steeljoint.reporting.pdf_report import ReportCompiler
from steeljoint.app.state import AppState

from steeljoint.domain.materials import MaterialSteel, BoltGrade
from steeljoint.domain.plates import Plate
from steeljoint.domain.bolts import Bolt
from steeljoint.domain.welds import WeldSegment
from steeljoint.domain.connection import Member
from steeljoint.domain.loads import LoadCase, MemberLoad
from steeljoint.geometry.kernel import Point2D, Point3D, LocalCoordinateSystem, Vector3D


class MplCanvas(FigureCanvas):
    """Interactive 3D canvas using Matplotlib with dark theme styling.

    Mouse interactions:
      • Left-drag          → Rotate (default Matplotlib 3D behaviour)
      • Scroll wheel       → Zoom in / out (scale all 3 axes symmetrically)
      • Middle-mouse drag  → Pan (translate all 3 axis ranges)
      • Shift + Left-drag  → Pan (same as middle-mouse, for trackpad users)
    """

    # ── Zoom sensitivity: 1.15 = 15% per scroll tick ──────────────────────
    _ZOOM_FACTOR = 1.15

    def __init__(self, width=6, height=5, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.fig.patch.set_facecolor('#121214')
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.ax.set_facecolor('#16161a')

        # Color of axes pane
        self.ax.xaxis.pane.set_facecolor('#121214')
        self.ax.yaxis.pane.set_facecolor('#121214')
        self.ax.zaxis.pane.set_facecolor('#121214')

        # Grid lines and labels styling
        self.ax.xaxis.label.set_color('#718096')
        self.ax.yaxis.label.set_color('#718096')
        self.ax.zaxis.label.set_color('#718096')
        self.ax.tick_params(colors='#718096')

        # Grid layout
        self.ax.xaxis.grid(True, color='#2d2d34', linestyle=':', linewidth=0.5)
        self.ax.yaxis.grid(True, color='#2d2d34', linestyle=':', linewidth=0.5)
        self.ax.zaxis.grid(True, color='#2d2d34', linestyle=':', linewidth=0.5)

        self.cbar = None

        # ── Pan state (must be attributes to prevent GC of closures) ──────
        self._pan_active = False          # True while pan gesture is live
        self._pan_start_xy  = (0.0, 0.0) # Screen coords at drag start
        self._pan_xlim = (0.0, 1.0)
        self._pan_ylim = (0.0, 1.0)
        self._pan_zlim = (0.0, 1.0)

        # ── Selection state ───────────────────────────────────────────────
        self._selected_type: str | None = None   # 'plate' | 'bolt' | 'weld'
        self._selected_id:   str | None = None
        self._press_xy: tuple | None = None      # screen coords at last press
        self._entity_registry: list  = []        # [{type, id, centroid}] rebuilt each plot_model
        # Callback set by MainWindow: fn(etype, eid, qt_global_x, qt_global_y, button)
        self.on_entity_selected = None

        super().__init__(self.fig)

        # Enable default Matplotlib 3D rotation (left-drag)
        self.ax.mouse_init()

        # ── Custom event connections (stored to prevent GC) ───────────────
        self._cid_scroll = self.mpl_connect('scroll_event',        self._on_scroll)
        self._cid_press  = self.mpl_connect('button_press_event',  self._on_pan_press)
        self._cid_motion = self.mpl_connect('motion_notify_event', self._on_pan_motion)
        self._cid_rel    = self.mpl_connect('button_release_event',self._on_pan_release)

    # ── Scroll-to-zoom ────────────────────────────────────────────────────
    def _on_scroll(self, event) -> None:
        """Symmetric zoom: scale all three axis ranges around their centres."""
        if event.inaxes is not self.ax:
            return
        factor = 1.0 / self._ZOOM_FACTOR if event.button == 'up' else self._ZOOM_FACTOR

        def _scale_lim(lim):
            lo, hi = lim
            mid = 0.5 * (lo + hi)
            half = 0.5 * (hi - lo) * factor
            return mid - half, mid + half

        self.ax.set_xlim3d(*_scale_lim(self.ax.get_xlim3d()))
        self.ax.set_ylim3d(*_scale_lim(self.ax.get_ylim3d()))
        self.ax.set_zlim3d(*_scale_lim(self.ax.get_zlim3d()))
        self.draw_idle()

    # ── Middle-mouse / Shift+left-drag pan ────────────────────────────────
    @staticmethod
    def _is_pan_button(event) -> bool:
        """Return True for middle-mouse or Shift+left-mouse."""
        return event.button == 2 or (event.button == 1 and event.key in ('shift', 'shift+shift'))

    def _on_pan_press(self, event) -> None:
        # Record press position for click-vs-drag detection (all buttons)
        if event.x is not None and event.y is not None:
            self._press_xy = (event.x, event.y)
        # Pan activation (middle mouse or Shift+left)
        if not self._is_pan_button(event):
            return
        self._pan_active = True
        self._pan_start_xy = (event.x, event.y)
        self._pan_xlim = self.ax.get_xlim3d()
        self._pan_ylim = self.ax.get_ylim3d()
        self._pan_zlim = self.ax.get_zlim3d()

    def _on_pan_motion(self, event) -> None:
        if not self._pan_active or event.x is None or event.y is None:
            return

        # Pixel delta normalised by canvas size
        w, h = self.get_width_height()
        dx = (event.x - self._pan_start_xy[0]) / w
        dy = (event.y - self._pan_start_xy[1]) / h

        # Map screen delta → world delta using current axis range
        def _shift_lim(lim, delta_frac):
            lo, hi = lim
            span = hi - lo
            shift = -delta_frac * span  # negative: drag right moves view right
            return lo + shift, hi + shift

        # Horizontal screen motion → X and Y pan; vertical → Z pan
        # (approximation that works well for isometric/front/side views)
        self.ax.set_xlim3d(*_shift_lim(self._pan_xlim, dx * 1.5))
        self.ax.set_ylim3d(*_shift_lim(self._pan_ylim, dx * 1.5))
        self.ax.set_zlim3d(*_shift_lim(self._pan_zlim, dy * 1.5))
        self.draw_idle()

    def _on_pan_release(self, event) -> None:
        if self._is_pan_button(event):
            self._pan_active = False

        # ── Click-vs-drag detection ────────────────────────────────────────
        # If the mouse barely moved between press and release → treat as click
        if self._press_xy is not None and event.x is not None and event.y is not None:
            dx = event.x - self._press_xy[0]
            dy = event.y - self._press_xy[1]
            moved_px = (dx * dx + dy * dy) ** 0.5
            if moved_px < 6.0 and event.button in (1, 3):
                self._handle_click(event)
        self._press_xy = None

    # ── Interactive 3D picking ────────────────────────────────────────────
    def _pick_entity_at(self, ex: float, ey: float, threshold_px: float = 28.0):
        """Project all entity centroids to screen space and return the nearest one.

        Returns (etype, eid) or (None, None) if nothing within threshold.
        """
        best_type, best_id, best_dist = None, None, float('inf')
        try:
            proj_mat = self.ax.get_proj()
            for entry in self._entity_registry:
                cx, cy, cz = entry['centroid']
                sx, sy, _ = _proj3d.proj_transform(cx, cy, cz, proj_mat)
                # Convert data coords → display (pixel) coords
                disp = self.ax.transData.transform((sx, sy))
                dist = ((disp[0] - ex) ** 2 + (disp[1] - ey) ** 2) ** 0.5
                if dist < best_dist and dist < threshold_px:
                    best_dist = dist
                    best_type = entry['type']
                    best_id   = entry['id']
        except Exception:
            pass
        return best_type, best_id

    def _handle_click(self, event) -> None:
        """Called on a short click (left or right). Picks entity and fires callback."""
        etype, eid = self._pick_entity_at(event.x, event.y)

        # Update internal selection
        self._selected_type = etype
        self._selected_id   = eid

        # Highlight: redraw to show yellow border (draw_idle — no full update_viewport)
        if etype is not None:
            self._draw_selection_highlight()

        # Fire MainWindow callback
        if callable(self.on_entity_selected):
            gpos = QCursor.pos()
            self.on_entity_selected(etype, eid, gpos.x(), gpos.y(), event.button)

    def _draw_selection_highlight(self) -> None:
        """Draw a yellow bounding circle/ring around the selected entity centroid."""
        if self._selected_id is None:
            return
        for entry in self._entity_registry:
            if entry['id'] == self._selected_id and entry['type'] == self._selected_type:
                cx, cy, cz = entry['centroid']
                # Draw a small yellow sphere marker at centroid
                self.ax.scatter(
                    [cx], [cy], [cz],
                    s=400, facecolors='none', edgecolors='#f6e05e',
                    linewidths=2.5, zorder=25, depthshade=False
                )
                self.draw_idle()
                return

    # ── 3D Geometry Helpers ───────────────────────────────────────────────

    @staticmethod
    def _make_cylinder_polygons(
        pa: np.ndarray,
        pb: np.ndarray,
        radius: float,
        n_sides: int = 8
    ) -> list:
        """Return a list of quad polygons forming a closed 3D cylinder from pa to pb."""
        # Cylinder axis
        axis = pb - pa
        length = np.linalg.norm(axis)
        if length < 1e-9:
            return []
        axis_u = axis / length

        # Build an orthogonal frame (u, v, axis_u)
        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(perp, axis_u)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        u = np.cross(axis_u, perp)
        u /= np.linalg.norm(u)
        v = np.cross(axis_u, u)

        angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
        ring_a = [pa + radius * (np.cos(a) * u + np.sin(a) * v) for a in angles]
        ring_b = [pb + radius * (np.cos(a) * u + np.sin(a) * v) for a in angles]

        quads = []
        for i in range(n_sides):
            j = (i + 1) % n_sides
            quads.append([ring_a[i], ring_a[j], ring_b[j], ring_b[i]])
        return quads

    @staticmethod
    def _make_cone_polygons(
        apex: np.ndarray,
        base_centre: np.ndarray,
        radius: float,
        n_sides: int = 8
    ) -> list:
        """Return triangle polygons forming a 3D cone pointing from base_centre toward apex."""
        axis = apex - base_centre
        length = np.linalg.norm(axis)
        if length < 1e-9:
            return []
        axis_u = axis / length

        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(perp, axis_u)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        u = np.cross(axis_u, perp)
        u /= np.linalg.norm(u)
        v = np.cross(axis_u, u)

        angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
        ring = [base_centre + radius * (np.cos(a) * u + np.sin(a) * v) for a in angles]

        tris = []
        for i in range(n_sides):
            j = (i + 1) % n_sides
            # Side face (triangle)
            tris.append([apex, ring[i], ring[j]])
            # Base cap (triangle fan)
            tris.append([base_centre, ring[j], ring[i]])
        return tris


    def clear_plot(self) -> None:
        self.ax.clear()
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None
            
        self.ax.set_xlabel('X (mm)')
        self.ax.set_ylabel('Y (mm)')
        self.ax.set_zlabel('Z (mm)')
        
        # HUD overlay (undeformed)
        self.ax.text2D(0.02, 0.95, "SteelJoint CBFEM Pro", transform=self.ax.transAxes, color='#3182ce', fontsize=10, fontweight='bold')
        self.ax.text2D(0.02, 0.90, "Undeformed Model Geometry\n(Run Analysis for Results)", transform=self.ax.transAxes, color='#718096', fontsize=8)
        self.draw()

    def plot_model(
        self,
        model: AnalysisModel,
        stresses: dict = None,
        U: np.ndarray = None,
        scale_factor: float = 1.0,
        contour_type: str = "stress",
        show_mesh: bool = True,
        bolt_utilization: dict = None,
        overall_status: str = None,
        governing_util: float = None,
        model_code: str = "EN1993-1-8",
        show_boundaries: bool = True,
        show_reactions: bool = True,
        reactions: np.ndarray = None,
        plate_alpha: float = 0.72
    ) -> None:
        """Plots the 3D finite element mesh with professional graphics: cone supports, cylinder welds/bolts."""
        self.ax.clear()
        
        # Clear colorbar if exists
        if self.cbar is not None:
            try:
                self.cbar.remove()
            except Exception:
                pass
            self.cbar = None
            
        self.ax.set_xlabel('X (mm)')
        self.ax.set_ylabel('Y (mm)')
        self.ax.set_zlabel('Z (mm)')

        # Plot plate mesh elements
        if model and model.elements:
            polygons = []
            face_colors = []
            
            # Find min/max for color mapping
            max_val = 1.0
            if contour_type == "stress" and stresses:
                max_val = max(1.0, max(val[3] for val in stresses.values()))
            elif contour_type == "plastic_strain" and stresses:
                max_val = 0.05 # 5% limit
                
            norm = mcolors.Normalize(vmin=0.0, vmax=max_val)
            import matplotlib as mpl
            cmap = mpl.colormaps['jet']

            for elem in model.elements:
                # 3D points of element nodes (support deformed geometry)
                pts = []
                for idx, nid in enumerate(elem.node_ids):
                    coord = elem.node_coords[idx].copy()
                    if U is not None and 6 * nid + 2 < len(U) and scale_factor > 0.0:
                        disp = U[6*nid : 6*nid+3]
                        coord += scale_factor * disp
                    pts.append(coord)
                polygons.append(pts)
                
                # Determine element color based on stress/strain contour selection
                if stresses and elem.id in stresses:
                    if contour_type == "stress":
                        val = stresses[elem.id][3]
                        rgba = list(cmap(norm(val)))
                    elif contour_type == "plastic_strain":
                        vm = stresses[elem.id][3]
                        peeq = getattr(elem, 'peeq', max(0.0, (vm - elem.fy) / elem.E))
                        rgba = list(cmap(norm(peeq)))
                    else:
                        rgba = [0.35, 0.45, 0.6, plate_alpha]
                else:
                    rgba = [0.35, 0.45, 0.6, plate_alpha]
                # Apply plate transparency to the alpha channel
                rgba[3] = plate_alpha
                face_colors.append(tuple(rgba))

            # Draw 3D faces
            edge_color = (0.25, 0.25, 0.3, 0.3) if show_mesh else 'none'
            poly_collection = Poly3DCollection(polygons, facecolors=face_colors, edgecolors=edge_color, linewidths=0.5)
            self.ax.add_collection3d(poly_collection)

            # Add Colorbar if active
            if stresses and contour_type in ["stress", "plastic_strain"]:
                mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
                mappable.set_array([])
                label = "Von Mises Stress (MPa)" if contour_type == "stress" else "Equivalent Plastic Strain PEEQ"
                self.cbar = self.fig.colorbar(mappable, ax=self.ax, shrink=0.5, aspect=15, pad=0.1)
                self.cbar.set_label(label, color='#cbd5e0', fontweight='bold', fontsize=8)
                self.cbar.ax.yaxis.set_tick_params(color='#cbd5e0', labelcolor='#cbd5e0', labelsize=8)

            # Auto scale axes based on geometry
            all_pts = np.vstack(polygons)
            min_lims = np.min(all_pts, axis=0)
            max_lims = np.max(all_pts, axis=0)
            
            # Standardize ranges
            max_range = np.max(max_lims - min_lims)
            mid = 0.5 * (max_lims + min_lims)
            self.ax.set_xlim(mid[0] - max_range/2.0, mid[0] + max_range/2.0)
            self.ax.set_ylim(mid[1] - max_range/2.0, mid[1] + max_range/2.0)
            self.ax.set_zlim(mid[2] - max_range/2.0, mid[2] + max_range/2.0)

        # Plot Support boundaries — 3D Cones (blue) pointing upward toward the support node
        if show_boundaries and model and model.boundary_conditions:
            cone_polys = []
            for bc in model.boundary_conditions:
                if any(bc.fixed_dofs) and bc.node_id < len(model.nodes):
                    apex = model.nodes[bc.node_id].to_array()
                    # Cone base is offset 18mm below the apex along Z
                    base = apex.copy()
                    base[2] -= 18.0
                    cone_polys.extend(self._make_cone_polygons(apex, base, radius=8.0, n_sides=10))
            if cone_polys:
                cone_col = Poly3DCollection(
                    cone_polys,
                    facecolors='#3182ce', edgecolors='#1a56db',
                    linewidths=0.4, alpha=0.90, zorder=8
                )
                self.ax.add_collection3d(cone_col)

        # Plot Applied loading forces (red quiver vector arrows)
        if show_boundaries and model and model.loads:
            load_origins = []
            load_vectors = []
            for ld in model.loads:
                if ld.node_id < len(model.nodes):
                    force_vec = np.array([ld.fx, ld.fy, ld.fz])
                    norm_f = np.linalg.norm(force_vec)
                    if norm_f > 1e-3:
                        node_coord = model.nodes[ld.node_id].to_array()
                        load_origins.append(node_coord)
                        # Scale arrow length to 35mm
                        load_vectors.append(35.0 * force_vec / norm_f)
                        
                        # Add magnitude text label at tail of load vector
                        tail = node_coord - 35.0 * force_vec / norm_f
                        val_kn = norm_f / 1000.0
                        self.ax.text(tail[0], tail[1], tail[2], f" F={val_kn:.1f}kN", color='#e74c3c', fontsize=8, fontweight='bold')
            if load_origins:
                load_origins = np.array(load_origins)
                load_vectors = np.array(load_vectors)
                # Position arrows so they point directly at nodes
                X = load_origins[:, 0] - load_vectors[:, 0]
                Y = load_origins[:, 1] - load_vectors[:, 1]
                Z = load_origins[:, 2] - load_vectors[:, 2]
                U_vec = load_vectors[:, 0]
                V_vec = load_vectors[:, 1]
                W_vec = load_vectors[:, 2]
                self.ax.quiver(
                    X, Y, Z, U_vec, V_vec, W_vec,
                    color='#e74c3c', length=1.0, normalize=False,
                    arrow_length_ratio=0.3, linewidth=1.8, zorder=9
                )

        # Plot Support Reactions (green quiver vector arrows)
        if show_reactions and reactions is not None and model and model.boundary_conditions:
            rx_origins = []
            rx_vectors = []
            for bc in model.boundary_conditions:
                if bc.node_id < len(model.nodes):
                    base_idx = 6 * bc.node_id
                    if base_idx + 2 < len(reactions):
                        rx = reactions[base_idx]
                        ry = reactions[base_idx + 1]
                        rz = reactions[base_idx + 2]
                        r_mag = np.linalg.norm(np.array([rx, ry, rz]))
                        if r_mag > 10.0: # reaction > 10 N
                            coord = model.nodes[bc.node_id].to_array()
                            if U is not None and base_idx + 2 < len(U) and scale_factor > 0.0:
                                coord += scale_factor * U[base_idx : base_idx + 3]
                            rx_origins.append(coord)
                            # Vector direction is positive reaction
                            vec = 35.0 * np.array([rx, ry, rz]) / r_mag
                            rx_vectors.append(vec)
                            
                            # Add text label at the head of the reaction vector
                            head = coord + vec
                            r_kn = r_mag / 1000.0
                            self.ax.text(head[0], head[1], head[2], f" R={r_kn:.1f}kN", color='#2ecc71', fontsize=8, fontweight='bold')
            if rx_origins:
                rx_origins = np.array(rx_origins)
                rx_vectors = np.array(rx_vectors)
                self.ax.quiver(
                    rx_origins[:, 0], rx_origins[:, 1], rx_origins[:, 2],
                    rx_vectors[:, 0], rx_vectors[:, 1], rx_vectors[:, 2],
                    color='#2ecc71', length=1.0, normalize=False,
                    arrow_length_ratio=0.3, linewidth=1.8, zorder=9
                )

        # Plot Bolts — 3D Cylinders with traffic-light colour
        if model:
            for bid, sids in model.bolt_spring_map.items():
                positions = []
                for sid in sids:
                    spring = model.springs[sid]
                    na, nb = spring.node_ids[0], spring.node_ids[1]
                    pa = spring.node_coords[0].copy()
                    pb = spring.node_coords[1].copy()
                    if U is not None and 6*na+5 < len(U) and scale_factor > 0.0:
                        pa += scale_factor * U[6*na : 6*na+3]
                        pb += scale_factor * U[6*nb : 6*nb+3]
                    positions.append(0.5 * (pa + pb))

                if positions:
                    midpoint = np.mean(positions, axis=0)

                    # Traffic light colour
                    util = bolt_utilization.get(bid, 0.0) if bolt_utilization else 0.0
                    if bolt_utilization is None:
                        col = '#d69e2e'
                    elif util < 0.95:
                        col = '#2ecc71'
                    elif util <= 1.0:
                        col = '#e67e22'
                    else:
                        col = '#e74c3c'

                    # Draw bolt as a 3D cylinder (radius=6mm, length=14mm)
                    # Oriented along X axis (typical bolt axis through plate)
                    half = np.array([7.0, 0.0, 0.0])
                    bolt_pa = midpoint - half
                    bolt_pb = midpoint + half
                    cyl = self._make_cylinder_polygons(bolt_pa, bolt_pb, radius=6.0, n_sides=10)
                    if cyl:
                        bolt_col = Poly3DCollection(
                            cyl,
                            facecolors=col, edgecolors='#111111',
                            linewidths=0.4, alpha=0.95, zorder=10
                        )
                        self.ax.add_collection3d(bolt_col)

                    # Bolt hole circle on plate surface (grey ring at midpoint, local YZ plane)
                    hole_angles = np.linspace(0.0, 2.0 * np.pi, 24)
                    hole_y = midpoint[1] + 6.0 * np.cos(hole_angles)
                    hole_z = midpoint[2] + 6.0 * np.sin(hole_angles)
                    hole_x = np.full_like(hole_y, midpoint[0])
                    self.ax.plot(hole_x, hole_y, hole_z, color='#2d2d34', linewidth=1.0, zorder=11)

        # Plot Welds — 3D Cylinders (yellow/gold) along weld spring axes
        if model:
            weld_polys_all = []
            for spring in model.springs:
                is_weld_spring = any(
                    spring.id in sids
                    for sids in model.weld_spring_map.values()
                )
                if is_weld_spring:
                    na, nb = spring.node_ids[0], spring.node_ids[1]
                    pa = spring.node_coords[0].copy()
                    pb = spring.node_coords[1].copy()
                    if U is not None and 6*na+5 < len(U) and scale_factor > 0.0:
                        pa += scale_factor * U[6*na : 6*na+3]
                        pb += scale_factor * U[6*nb : 6*nb+3]
                    weld_polys_all.extend(
                        self._make_cylinder_polygons(pa, pb, radius=3.5, n_sides=6)
                    )
            if weld_polys_all:
                weld_col = Poly3DCollection(
                    weld_polys_all,
                    facecolors='#f6ad55', edgecolors='#d69e2e',
                    linewidths=0.3, alpha=0.95, zorder=5
                )
                self.ax.add_collection3d(weld_col)

        # HUD Overlay text inside plot
        self.ax.text2D(0.02, 0.95, "SteelJoint CBFEM Pro", transform=self.ax.transAxes, color='#3182ce', fontsize=10, fontweight='bold')
        if stresses:
            hud_text = f"Status: {overall_status}\nMax Utility: {governing_util * 100.0:.1f}%\nCode: {model_code}"
            self.ax.text2D(0.02, 0.82, hud_text, transform=self.ax.transAxes, color='#cbd5e0', fontsize=8)
        else:
            self.ax.text2D(0.02, 0.90, "Undeformed Model Geometry\n(Run Analysis for Results)", transform=self.ax.transAxes, color='#718096', fontsize=8)

        self.draw()


class MainWindow(QMainWindow):
    """Application main window providing UI controls and action bindings."""

    def __init__(self):
        super().__init__()
        self.state = AppState()
        
        # Initialize default engineering analysis settings
        if not hasattr(self.state, "mesh_size"):
            self.state.mesh_size = 15.0
        if not hasattr(self.state, "max_steps"):
            self.state.max_steps = 5
        if not hasattr(self.state, "max_iterations"):
            self.state.max_iterations = 15
        if not hasattr(self.state, "conv_tol"):
            self.state.conv_tol = 1e-3
        if not hasattr(self.state, "hardening_h"):
            self.state.hardening_h = 1000.0

        self.setWindowTitle("SteelJoint CBFEM Pro — Production MVP")
        self.resize(1300, 850)

        self.active_widgets = {}
        self.current_editing_type = None
        self.current_editing_id = None

        # Build UI layouts
        self.setup_ui()
        self.load_sample_project()

    def setup_ui(self) -> None:
        # Menus
        menubar = self.menuBar()
        file_menu = menubar.addMenu("File")
        
        open_action = file_menu.addAction("Open Project")
        open_action.triggered.connect(self.on_open_project)

        save_action = file_menu.addAction("Save Project")
        save_action.triggered.connect(self.on_save_project)

        report_action = file_menu.addAction("Export Calculation Report")
        report_action.triggered.connect(self.on_export_report)

        file_menu.addSeparator()
        exit_action = file_menu.addAction("Exit")
        exit_action.triggered.connect(self.close)

        # Main overall layout
        central_container = QWidget()
        self.setCentralWidget(central_container)
        root_layout = QVBoxLayout(central_container)
        root_layout.setContentsMargins(5, 5, 5, 5)
        root_layout.setSpacing(5)

        # -------------------------------------------------------------
        # TOP RIBBON PANEL (Toolbar Groups)
        # -------------------------------------------------------------
        ribbon_widget = QWidget()
        ribbon_widget.setObjectName("RibbonWidget")
        ribbon_widget.setStyleSheet("""
            QWidget#RibbonWidget {
                background-color: #16161a;
                border-bottom: 2px solid #2d2d34;
            }
        """)
        ribbon_layout = QHBoxLayout(ribbon_widget)
        ribbon_layout.setContentsMargins(5, 2, 5, 5)
        ribbon_layout.setSpacing(10)

        # Group 1: Project Operations
        group_project = QGroupBox("Project")
        gp_layout = QHBoxLayout(group_project)
        gp_layout.setContentsMargins(4, 4, 4, 4)
        btn_open = QPushButton("Open")
        btn_open.clicked.connect(self.on_open_project)
        btn_save = QPushButton("Save")
        btn_save.clicked.connect(self.on_save_project)
        btn_report = QPushButton("Report")
        btn_report.clicked.connect(self.on_export_report)
        gp_layout.addWidget(btn_open)
        gp_layout.addWidget(btn_save)
        gp_layout.addWidget(btn_report)
        ribbon_layout.addWidget(group_project)

        # Group 2: Quick Design Templates
        group_templates = QGroupBox("Templates")
        gt_layout = QHBoxLayout(group_templates)
        gt_layout.setContentsMargins(4, 4, 4, 4)
        btn_moment = QPushButton("Moment End-Plate")
        btn_moment.clicked.connect(self.load_sample_moment_connection)
        btn_shear = QPushButton("Shear Fin-Plate")
        btn_shear.clicked.connect(self.load_sample_shear_connection)
        gt_layout.addWidget(btn_moment)
        gt_layout.addWidget(btn_shear)
        ribbon_layout.addWidget(group_templates)

        # Group 3: Solvers & Run
        group_run = QGroupBox("Analysis")
        gr_layout = QHBoxLayout(group_run)
        gr_layout.setContentsMargins(4, 4, 4, 4)
        self.btn_validate = QPushButton("Validate")
        self.btn_validate.clicked.connect(self.on_validate_model)
        self.btn_run = QPushButton("Calculate")
        self.btn_run.setObjectName("BtnCalculate")
        self.btn_run.clicked.connect(self.on_run_analysis)
        gr_layout.addWidget(self.btn_validate)
        gr_layout.addWidget(self.btn_run)
        ribbon_layout.addWidget(group_run)

        # Group 4: Preset Views (CAD Camera angles — all 7 standard directions)
        group_camera = QGroupBox("Preset Views")
        gc_layout = QHBoxLayout(group_camera)
        gc_layout.setContentsMargins(4, 4, 4, 4)
        gc_layout.setSpacing(4)
        btn_iso = QPushButton("⊡ ISO")
        btn_iso.setToolTip("Isometric view (elev=30°, azim=-45°)")
        btn_iso.clicked.connect(self.on_view_iso)
        btn_top = QPushButton("⬆ Top")
        btn_top.setToolTip("Top view — XY plane (elev=90°)")
        btn_top.clicked.connect(self.on_view_top)
        btn_bottom = QPushButton("⬇ Bot")
        btn_bottom.setToolTip("Bottom view — XY plane from below (elev=-90°)")
        btn_bottom.clicked.connect(self.on_view_bottom)
        btn_front = QPushButton("▶ Front")
        btn_front.setToolTip("Front view — XZ plane (azim=-90°)")
        btn_front.clicked.connect(self.on_view_front)
        btn_back = QPushButton("◀ Back")
        btn_back.setToolTip("Back view — XZ plane from rear (azim=90°)")
        btn_back.clicked.connect(self.on_view_back)
        btn_right = QPushButton("▷ Right")
        btn_right.setToolTip("Right side view — YZ plane (azim=0°)")
        btn_right.clicked.connect(self.on_view_right)
        btn_left = QPushButton("◁ Left")
        btn_left.setToolTip("Left side view — YZ plane from left (azim=180°)")
        btn_left.clicked.connect(self.on_view_left)
        gc_layout.addWidget(btn_iso)
        gc_layout.addWidget(btn_top)
        gc_layout.addWidget(btn_bottom)
        gc_layout.addWidget(btn_front)
        gc_layout.addWidget(btn_back)
        gc_layout.addWidget(btn_right)
        gc_layout.addWidget(btn_left)
        ribbon_layout.addWidget(group_camera)

        ribbon_layout.addStretch()
        root_layout.addWidget(ribbon_widget)

        # -------------------------------------------------------------
        # SPLITTER & MAIN SUB-PANELS
        # -------------------------------------------------------------
        main_splitter = QSplitter(Qt.Horizontal)
        root_layout.addWidget(main_splitter)

        # Left Panel (Project Hierarchy Tree + CAD Actions toolbar)
        nav_widget = QWidget()
        nav_layout = QVBoxLayout(nav_widget)
        nav_layout.setContentsMargins(0, 0, 0, 0)
        
        nav_title = QLabel("Connection Tree")
        nav_title.setStyleSheet("color: #3182ce; padding-bottom: 2px;")
        nav_layout.addWidget(nav_title)

        # CAD Actions Toolbar above tree
        tree_toolbar = QHBoxLayout()
        tree_toolbar.setSpacing(4)
        
        btn_add = QPushButton("➕ Add Component")
        btn_add.setToolTip("Add a new Plate, Bolt, Weld or Load case")
        add_menu = QMenu(self)
        act_add_plate = add_menu.addAction("Plate")
        act_add_bolt = add_menu.addAction("Bolt")
        act_add_weld = add_menu.addAction("Weld Segment")
        act_add_lcase = add_menu.addAction("Load Case")
        
        act_add_plate.triggered.connect(self.on_add_plate)
        act_add_bolt.triggered.connect(self.on_add_bolt)
        act_add_weld.triggered.connect(self.on_add_weld)
        act_add_lcase.triggered.connect(self.on_add_load_case)
        btn_add.setMenu(add_menu)
        
        btn_del = QPushButton("➖ Delete")
        btn_del.setToolTip("Delete selected component")
        btn_del.clicked.connect(self.on_delete_selected_component)
        
        tree_toolbar.addWidget(btn_add)
        tree_toolbar.addWidget(btn_del)
        nav_layout.addLayout(tree_toolbar)
        
        self.tree_view = QTreeView()
        self.tree_model = QStandardItemModel()
        self.tree_view.setModel(self.tree_model)
        self.tree_view.setHeaderHidden(True)
        self.tree_view.clicked.connect(self.on_tree_item_clicked)
        nav_layout.addWidget(self.tree_view)
        main_splitter.addWidget(nav_widget)

        # Central Viewports Panel
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(0, 0, 0, 0)
        
        # -------------------------------------------------------------
        # DASHBOARD STATUS FRAME (Idea Statica Style)
        # -------------------------------------------------------------
        self.dashboard_frame = QFrame()
        self.dashboard_frame.setObjectName("DashboardFrame")
        dash_layout = QHBoxLayout(self.dashboard_frame)
        dash_layout.setContentsMargins(5, 5, 5, 5)
        dash_layout.setSpacing(10)

        # Card 1: Overall status
        self.card_overall = QFrame()
        self.card_overall.setObjectName("CardOverall")
        self.card_overall.setProperty("class", "DashboardCard")
        co_lay = QVBoxLayout(self.card_overall)
        co_lay.setContentsMargins(6, 4, 6, 4)
        lbl_co_title = QLabel("OVERALL")
        lbl_co_title.setProperty("class", "DashboardTitle")
        self.lbl_co_val = QLabel("NOT RUN")
        self.lbl_co_val.setProperty("class", "DashboardValue")
        co_lay.addWidget(lbl_co_title)
        co_lay.addWidget(self.lbl_co_val)
        dash_layout.addWidget(self.card_overall)

        # Card 2: Plates (strain)
        self.card_plates = QFrame()
        self.card_plates.setProperty("class", "DashboardCard")
        cp_lay = QVBoxLayout(self.card_plates)
        cp_lay.setContentsMargins(6, 4, 6, 4)
        lbl_cp_title = QLabel("PLATES (STRAIN)")
        lbl_cp_title.setProperty("class", "DashboardTitle")
        self.lbl_cp_val = QLabel("-")
        self.lbl_cp_val.setProperty("class", "DashboardValue")
        cp_lay.addWidget(lbl_cp_title)
        cp_lay.addWidget(self.lbl_cp_val)
        dash_layout.addWidget(self.card_plates)

        # Card 3: Bolts (ratio)
        self.card_bolts = QFrame()
        self.card_bolts.setProperty("class", "DashboardCard")
        cb_lay = QVBoxLayout(self.card_bolts)
        cb_lay.setContentsMargins(6, 4, 6, 4)
        lbl_cb_title = QLabel("BOLTS (UTIL)")
        lbl_cb_title.setProperty("class", "DashboardTitle")
        self.lbl_cb_val = QLabel("-")
        self.lbl_cb_val.setProperty("class", "DashboardValue")
        cb_lay.addWidget(lbl_cb_title)
        cb_lay.addWidget(self.lbl_cb_val)
        dash_layout.addWidget(self.card_bolts)

        # Card 4: Welds (ratio)
        self.card_welds = QFrame()
        self.card_welds.setProperty("class", "DashboardCard")
        cw_lay = QVBoxLayout(self.card_welds)
        cw_lay.setContentsMargins(6, 4, 6, 4)
        lbl_cw_title = QLabel("WELDS (UTIL)")
        lbl_cw_title.setProperty("class", "DashboardTitle")
        self.lbl_cw_val = QLabel("-")
        self.lbl_cw_val.setProperty("class", "DashboardValue")
        cw_lay.addWidget(lbl_cw_title)
        cw_lay.addWidget(self.lbl_cw_val)
        dash_layout.addWidget(self.card_welds)

        center_layout.addWidget(self.dashboard_frame)

        # Tab widget for multiple tables & graphs
        self.tabs = QTabWidget()
        
        # 3D Viewport container
        viewport_container = QWidget()
        viewport_layout = QVBoxLayout(viewport_container)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        
        self.canvas = MplCanvas(width=6, height=5, dpi=100)
        viewport_layout.addWidget(self.canvas)
        
        # Viewport controls bar
        ctrl_bar = QHBoxLayout()
        ctrl_bar.setContentsMargins(10, 2, 10, 5)
        
        ctrl_bar.addWidget(QLabel("Contour Map:"))
        self.combo_contour = QComboBox()
        self.combo_contour.addItems(["Von Mises Stress", "Equivalent Plastic Strain (PEEQ)", "None"])
        self.combo_contour.currentIndexChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.combo_contour)
        
        ctrl_bar.addWidget(QLabel("Deformation Scale:"))
        self.combo_scale = QComboBox()
        self.combo_scale.addItems(["Undeformed", "1x (True)", "5x", "10x", "50x", "100x"])
        self.combo_scale.setCurrentText("10x")
        self.combo_scale.currentIndexChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.combo_scale)
        
        self.chk_mesh = QCheckBox("Show Mesh Lines")
        self.chk_mesh.setChecked(True)
        self.chk_mesh.stateChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.chk_mesh)

        self.chk_boundaries = QCheckBox("Show Support & Loads")
        self.chk_boundaries.setChecked(True)
        self.chk_boundaries.stateChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.chk_boundaries)

        self.chk_reactions = QCheckBox("Show Support Reactions")
        self.chk_reactions.setChecked(True)
        self.chk_reactions.stateChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.chk_reactions)

        ctrl_bar.addWidget(QLabel("  Plate α:"))
        self.slider_alpha = QSlider(Qt.Horizontal)
        self.slider_alpha.setMinimum(15)    # 0.15 min (still semi-transparent)
        self.slider_alpha.setMaximum(100)   # 1.00 max (fully opaque)
        self.slider_alpha.setValue(72)      # 0.72 default
        self.slider_alpha.setFixedWidth(90)
        self.slider_alpha.setToolTip("Plate surface transparency (0.15 = transparent  →  1.0 = opaque)")
        self.slider_alpha.valueChanged.connect(self.update_viewport)
        ctrl_bar.addWidget(self.slider_alpha)
        self.lbl_alpha = QLabel("0.72")
        self.lbl_alpha.setFixedWidth(30)
        ctrl_bar.addWidget(self.lbl_alpha)
        
        ctrl_bar.addStretch()
        viewport_layout.addLayout(ctrl_bar)
        
        self.tabs.addTab(viewport_container, "3D Viewport")
        
        # Overall Summary Tab
        self.results_table = QTableWidget()
        self.results_table.setColumnCount(5)
        self.results_table.setHorizontalHeaderLabels(["Component", "Check", "Demand", "Capacity", "Ratio"])
        self.results_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.results_table, "Governing Checks")

        # Plates Detailed Check Tab (shows code clause and formula)
        self.plates_table = QTableWidget()
        self.plates_table.setColumnCount(9)
        self.plates_table.setHorizontalHeaderLabels(["Plate ID", "Material", "Thickness (mm)", "Max Stress (MPa)", "Max PEEQ (%)", "Status", "Ratio", "Code Clause", "Formula"])
        self.plates_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.plates_table, "Plates Check")

        # Bolts Detailed Check Tab (shows code clause and formula)
        self.bolts_table = QTableWidget()
        self.bolts_table.setColumnCount(12)
        self.bolts_table.setHorizontalHeaderLabels(["Bolt ID", "Grade", "Diameter (mm)", "Tension (N)", "Ten Cap (N)", "Shear (N)", "Shear Cap (N)", "Bear Ratio (%)", "Gov Ratio", "Status", "Code Clause", "Formula"])
        self.bolts_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.bolts_table, "Bolts Check")

        # Welds Detailed Check Tab (shows code clause and formula)
        self.welds_table = QTableWidget()
        self.welds_table.setColumnCount(9)
        self.welds_table.setHorizontalHeaderLabels(["Weld ID", "Plates Joined", "Throat (mm)", "Max Stress (MPa)", "Weld Capacity (MPa)", "Status", "Ratio", "Code Clause", "Formula"])
        self.welds_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tabs.addTab(self.welds_table, "Welds Check")

        # Design Macros Tab
        macro_container = QWidget()
        macro_layout = QVBoxLayout(macro_container)
        macro_layout.setSpacing(10)
        macro_layout.setContentsMargins(5, 5, 5, 5)
        
        # Sub tabs for categorization
        macro_subtabs = QTabWidget()
        
        # Tab 1: Basic Elements
        basic_elements_tab = QWidget()
        basic_elements_layout = QHBoxLayout(basic_elements_tab)
        basic_elements_layout.setSpacing(10)
        
        g_bolt_grid = QGroupBox("Bolt Grid Generator")
        grid_form = QFormLayout(g_bolt_grid)
        self.macro_rows = QLineEdit("2")
        self.macro_cols = QLineEdit("2")
        self.macro_row_space = QLineEdit("100.0")
        self.macro_col_space = QLineEdit("50.0")
        self.macro_start_y = QLineEdit("25.0")
        self.macro_start_z = QLineEdit("25.0")
        grid_form.addRow("Grid Rows (Z axis):", self.macro_rows)
        grid_form.addRow("Grid Columns (Y axis):", self.macro_cols)
        grid_form.addRow("Row Spacing (mm):", self.macro_row_space)
        grid_form.addRow("Column Spacing (mm):", self.macro_col_space)
        grid_form.addRow("Start offset Y (mm):", self.macro_start_y)
        grid_form.addRow("Start offset Z (mm):", self.macro_start_z)
        btn_gen_bolts = QPushButton("⚡ Generate Bolt Grid")
        btn_gen_bolts.clicked.connect(self.on_generate_bolt_grid_macro)
        grid_form.addRow("", btn_gen_bolts)
        basic_elements_layout.addWidget(g_bolt_grid)
        
        g_stiffener = QGroupBox("Column Stiffener Generator")
        stiff_form = QFormLayout(g_stiffener)
        self.macro_stiff_thick = QLineEdit("10.0")
        self.macro_stiff_width = QLineEdit("30.0")
        self.macro_stiff_z = QLineEdit("50.0")
        stiff_form.addRow("Stiffener Thickness (mm):", self.macro_stiff_thick)
        stiff_form.addRow("Stiffener Width along X (mm):", self.macro_stiff_width)
        stiff_form.addRow("Elevation height Z (mm):", self.macro_stiff_z)
        btn_gen_stiff = QPushButton("⚡ Generate Stiffeners")
        btn_gen_stiff.clicked.connect(self.on_generate_stiffeners_macro)
        stiff_form.addRow("", btn_gen_stiff)
        basic_elements_layout.addWidget(g_stiffener)
        
        macro_subtabs.addTab(basic_elements_tab, "⚙️ Basic Components")
        
        # Tab 2: Connection Wizards
        wizards_tab = QWidget()
        wizards_layout = QHBoxLayout(wizards_tab)
        wizards_layout.setSpacing(10)
        
        g_fin_plate = QGroupBox("Fin Plate / Shear Tab")
        fin_form = QFormLayout(g_fin_plate)
        self.macro_fin_h = QLineEdit("150.0")
        self.macro_fin_w = QLineEdit("80.0")
        self.macro_fin_t = QLineEdit("10.0")
        self.macro_fin_bolts = QLineEdit("2")
        self.macro_fin_weld = QLineEdit("6.0")
        fin_form.addRow("Fin Plate Height (mm):", self.macro_fin_h)
        fin_form.addRow("Fin Plate Width (mm):", self.macro_fin_w)
        fin_form.addRow("Fin Plate Thickness (mm):", self.macro_fin_t)
        fin_form.addRow("Number of Bolts:", self.macro_fin_bolts)
        fin_form.addRow("Weld Throat (mm):", self.macro_fin_weld)
        btn_gen_fin = QPushButton("⚡ Generate Fin Plate")
        btn_gen_fin.clicked.connect(self.on_generate_fin_plate_macro)
        fin_form.addRow("", btn_gen_fin)
        wizards_layout.addWidget(g_fin_plate)
        
        g_base_plate = QGroupBox("Base Plate & Anchors")
        bp_form = QFormLayout(g_base_plate)
        self.macro_bp_w_y = QLineEdit("200.0")
        self.macro_bp_w_z = QLineEdit("300.0")
        self.macro_bp_t = QLineEdit("20.0")
        self.macro_bp_gauge = QLineEdit("140.0")
        self.macro_bp_pitch = QLineEdit("220.0")
        self.macro_bp_dia = QLineEdit("20.0")
        bp_form.addRow("Base Plate Width Y (mm):", self.macro_bp_w_y)
        bp_form.addRow("Base Plate Height Z (mm):", self.macro_bp_w_z)
        bp_form.addRow("Base Plate Thickness (mm):", self.macro_bp_t)
        bp_form.addRow("Anchor Horiz Gauge (mm):", self.macro_bp_gauge)
        bp_form.addRow("Anchor Vert Pitch (mm):", self.macro_bp_pitch)
        bp_form.addRow("Anchor Diameter (mm):", self.macro_bp_dia)
        btn_gen_bp = QPushButton("⚡ Generate Base Plate")
        btn_gen_bp.clicked.connect(self.on_generate_base_plate_macro)
        bp_form.addRow("", btn_gen_bp)
        wizards_layout.addWidget(g_base_plate)
        
        macro_subtabs.addTab(wizards_tab, "🏗️ Connection Wizards")
        
        macro_layout.addWidget(macro_subtabs)
        self.tabs.addTab(macro_container, "🪄 Design Macros")

        # Python Script Console Tab
        script_container = QWidget()
        script_layout = QVBoxLayout(script_container)
        script_layout.setSpacing(10)
        script_layout.setContentsMargins(5, 5, 5, 5)
        
        script_header = QHBoxLayout()
        script_header.addWidget(QLabel("Automation Template:"))
        self.combo_script_templates = QComboBox()
        self.combo_script_templates.addItems([
            "Select a scripting template...",
            "Circular Flange Splice with Radial Ribs",
            "Truss Gusset Plate with Bracing Members",
            "Gusset Plate with Bevel Cut and Auto-Welds"
        ])
        self.combo_script_templates.currentIndexChanged.connect(self.on_script_template_changed)
        script_header.addWidget(self.combo_script_templates)
        
        self.btn_run_script = QPushButton("⚡ Execute Script")
        self.btn_run_script.setObjectName("BtnCalculate")
        self.btn_run_script.clicked.connect(self.on_execute_python_script)
        script_header.addWidget(self.btn_run_script)
        
        # File operations and utility actions
        btn_import_script = QPushButton("📂 Import")
        btn_import_script.clicked.connect(self.on_import_python_script)
        script_header.addWidget(btn_import_script)
        
        btn_export_script = QPushButton("💾 Export")
        btn_export_script.clicked.connect(self.on_export_python_script)
        script_header.addWidget(btn_export_script)
        
        btn_clear_script = QPushButton("🧹 Clear")
        btn_clear_script.clicked.connect(lambda: self.script_editor.clear())
        script_header.addWidget(btn_clear_script)
        
        btn_sdk_guide = QPushButton("📖 SDK Guide")
        btn_sdk_guide.clicked.connect(self.on_view_sdk_guide)
        script_header.addWidget(btn_sdk_guide)
        
        script_layout.addLayout(script_header)
        
        # Splitter for Editor (Left) and Terminal (Right)
        script_splitter = QSplitter(Qt.Horizontal)
        
        self.script_editor = QTextEdit()
        default_code = """# SteelJoint CBFEM Pro - Python Scripting Console
# Use high-level helper functions:
# - clear_project()
# - add_plate(id, thickness, w, h, x, y, z, axis_x, axis_y)
# - add_bolt(id, x, y, z, diameter, grade, connected_plates)
# - add_bolt_grid(start_y, start_z, rows, cols, dy, dz, x, diameter)
# - add_bolt_circle(cy, cz, radius, count, x, diameter)
# - add_weld(id, start_x, start_y, start_z, end_x, end_y, end_z, thickness)

print("Current Plates in project:", [p.id for p in project.plates])
"""
        self.script_editor.setPlainText(default_code)
        script_splitter.addWidget(self.script_editor)
        
        # Terminal display for output
        terminal_container = QWidget()
        terminal_layout = QVBoxLayout(terminal_container)
        terminal_layout.setContentsMargins(0, 0, 0, 0)
        terminal_label = QLabel("🐍 Script Execution Log:")
        terminal_label.setStyleSheet("color: #3182ce; font-weight: bold;")
        self.script_terminal = QTextEdit()
        self.script_terminal.setReadOnly(True)
        self.script_terminal.setStyleSheet("background-color: #050508; color: #38bdf8; font-family: 'Consolas', monospace; font-size: 11px;")
        terminal_layout.addWidget(terminal_label)
        terminal_layout.addWidget(self.script_terminal)
        script_splitter.addWidget(terminal_container)
        
        script_layout.addWidget(script_splitter)
        
        self.tabs.addTab(script_container, "🐍 Python Script Console")

        # Center vertical splitter (tabs on top, logs at the bottom)
        center_splitter = QSplitter(Qt.Vertical)
        center_splitter.addWidget(self.tabs)
        
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 5, 0, 0)
        
        diag_title = QLabel("System Log & Diagnostics Console")
        diag_title.setStyleSheet("color: #718096; padding-bottom: 2px;")
        bottom_layout.addWidget(diag_title)
        
        self.console = QTextEdit()
        self.console.setReadOnly(True)
        bottom_layout.addWidget(self.console)
        
        center_splitter.addWidget(bottom_widget)
        center_layout.addWidget(center_splitter)
        
        main_splitter.addWidget(center_widget)

        # Right Inspector Panel
        prop_container = QWidget()
        prop_layout = QVBoxLayout(prop_container)
        prop_layout.setContentsMargins(0, 0, 0, 0)
        prop_title = QLabel("Property Inspector")
        prop_title.setStyleSheet("color: #3182ce; padding-bottom: 2px;")
        prop_layout.addWidget(prop_title)

        inspector_box = QGroupBox("Properties")
        self.prop_form = QFormLayout(inspector_box)
        self.prop_form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        self.prop_form.setLabelAlignment(Qt.AlignLeft)
        
        prop_layout.addWidget(inspector_box)
        prop_layout.addStretch()
        main_splitter.addWidget(prop_container)

        # Adjust initial sizes
        main_splitter.setSizes([220, 730, 350])

    def log(self, text: str) -> None:
        self.console.append(text)

    # -------------------------------------------------------------
    # CAMERA PRESET CLICKS
    # -------------------------------------------------------------
    def on_view_iso(self) -> None:
        self.canvas.ax.view_init(elev=30, azim=-45)
        self.canvas.draw()
        self.log("[Camera] Isometric view (elev=30°, azim=-45°).")

    def on_view_top(self) -> None:
        self.canvas.ax.view_init(elev=90, azim=-90)
        self.canvas.draw()
        self.log("[Camera] Top view — XY plane from above (elev=90°).")

    def on_view_bottom(self) -> None:
        self.canvas.ax.view_init(elev=-90, azim=-90)
        self.canvas.draw()
        self.log("[Camera] Bottom view — XY plane from below (elev=-90°).")

    def on_view_front(self) -> None:
        self.canvas.ax.view_init(elev=0, azim=-90)
        self.canvas.draw()
        self.log("[Camera] Front view — XZ plane (azim=-90°).")

    def on_view_back(self) -> None:
        self.canvas.ax.view_init(elev=0, azim=90)
        self.canvas.draw()
        self.log("[Camera] Back view — XZ plane from rear (azim=90°).")

    def on_view_right(self) -> None:
        self.canvas.ax.view_init(elev=0, azim=0)
        self.canvas.draw()
        self.log("[Camera] Right side view — YZ plane (azim=0°).")

    def on_view_left(self) -> None:
        self.canvas.ax.view_init(elev=0, azim=180)
        self.canvas.draw()
        self.log("[Camera] Left side view — YZ plane from left (azim=180°).")

    # -------------------------------------------------------------
    # CONNECTION INITIALIZATIONS (TEMPLATES)
    # -------------------------------------------------------------
    def load_sample_project(self) -> None:
        self.load_sample_moment_connection()

    def load_sample_moment_connection(self) -> None:
        project = ConnectionProject(id="EP_moment", name="Moment End-Plate Connection")
        
        # Add S235 Steel
        mat = MaterialSteel(id="S235", name="Steel S235 JR", fy=235.0, fu=360.0)
        project.materials.append(mat)
        
        # Add 8.8 Bolt Grade
        bg = BoltGrade(id="8.8", name="Bolt Class 8.8", fyb=640.0, fub=800.0)
        project.bolt_grades.append(bg)

        # Support base plate: 100x150 mm, thickness 15 mm
        vertices_support = [Point2D(x=0.0, y=0.0), Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=150.0), Point2D(x=0.0, y=150.0)]
        support_lcs = LocalCoordinateSystem(
            origin=Point3D(x=0.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
            axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
        )
        support_plate = Plate(
            id="PL_support", 
            thickness=15.0, 
            material_id="S235", 
            vertices_2d=vertices_support,
            lcs=support_lcs
        )
        project.plates.append(support_plate)

        # Loaded moment plate: 100x150 mm, thickness 10 mm, offset
        vertices_loaded = [Point2D(x=0.0, y=0.0), Point2D(x=100.0, y=0.0), Point2D(x=100.0, y=150.0), Point2D(x=0.0, y=150.0)]
        loaded_lcs = LocalCoordinateSystem(
            origin=Point3D(x=10.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
            axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
        )
        loaded_plate = Plate(
            id="PL_loaded", 
            thickness=10.0, 
            material_id="S235", 
            vertices_2d=vertices_loaded,
            lcs=loaded_lcs
        )
        project.plates.append(loaded_plate)

        # Connect with 4 bolts
        bolt_coords = [
            Point3D(x=5.0, y=25.0, z=25.0),
            Point3D(x=5.0, y=75.0, z=25.0),
            Point3D(x=5.0, y=25.0, z=125.0),
            Point3D(x=5.0, y=75.0, z=125.0)
        ]
        for i, coord in enumerate(bolt_coords):
            bolt = Bolt(
                id=f"B{i+1}",
                diameter=16.0,
                grade_id="8.8",
                position=coord,
                connected_plates=["PL_support", "PL_loaded"]
            )
            project.bolts.append(bolt)

        # Add welded lines (Moment connection has 2 vertical fillet welds)
        weld1 = WeldSegment(
            id="W1",
            start=Point3D(x=0.0, y=0.0, z=0.0),
            end=Point3D(x=0.0, y=0.0, z=150.0),
            throat_thickness=6.0,
            connected_plates=["PL_support", "PL_loaded"]
        )
        project.welds.append(weld1)

        # Define member
        m_loaded = Member(
            id="M_loaded",
            name="Beam flange",
            cross_section_id="HEB200",
            material_id="S235",
            lcs=LocalCoordinateSystem(origin=Point3D(x=10.0, y=0.0, z=0.0)),
            is_bearing=False
        )
        project.members.append(m_loaded)

        # Define loads
        lcase = LoadCase(id="LC1", name="Ultimate Gravity load")
        mload = MemberLoad(member_id="M_loaded", N=-50000.0, Vy=0.0, Vz=0.0) # 50 kN compression
        lcase.member_loads.append(mload)
        project.load_cases.append(lcase)

        self.state.set_project(project)
        self.rebuild_model_and_viewport()
        self.log("Loaded End-Plate Moment Connection template successfully.")

    def load_sample_shear_connection(self) -> None:
        project = ConnectionProject(
            id="example_shear_connection",
            name="Bolted Fin-Plate Shear Connection",
            design_code="EN1993-1-8"
        )
        
        steel_S275 = MaterialSteel(id="S275", name="Steel S275 JR", fy=275.0, fu=430.0)
        project.materials.append(steel_S275)

        bolt_8_8 = BoltGrade(id="8.8", name="Grade 8.8 Structural Bolt", fyb=640.0, fub=800.0)
        project.bolt_grades.append(bolt_8_8)

        # PL_support (welded to column flange): 80x150 mm, 10mm thick
        support_vertices = [
            Point2D(x=0.0, y=0.0),
            Point2D(x=80.0, y=0.0),
            Point2D(x=80.0, y=150.0),
            Point2D(x=0.0, y=150.0)
        ]
        pl_support = Plate(
            id="PL_support",
            thickness=10.0,
            material_id="S275",
            vertices_2d=support_vertices,
            lcs=LocalCoordinateSystem(
                origin=Point3D(x=0.0, y=0.0, z=0.0),
                axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
            )
        )
        project.plates.append(pl_support)

        # PL_loaded (connecting shear plate): 80x150 mm, 10mm thick, offset by 10mm
        loaded_vertices = [
            Point2D(x=0.0, y=0.0),
            Point2D(x=80.0, y=0.0),
            Point2D(x=80.0, y=150.0),
            Point2D(x=0.0, y=150.0)
        ]
        pl_loaded = Plate(
            id="PL_loaded",
            thickness=10.0,
            material_id="S275",
            vertices_2d=loaded_vertices,
            lcs=LocalCoordinateSystem(
                origin=Point3D(x=10.0, y=0.0, z=0.0),
                axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
            )
        )
        project.plates.append(pl_loaded)

        # Connect with 2 bolts
        bolt1 = Bolt(
            id="B1",
            diameter=16.0,
            grade_id="8.8",
            position=Point3D(x=5.0, y=40.0, z=40.0),
            connected_plates=["PL_support", "PL_loaded"]
        )
        bolt2 = Bolt(
            id="B2",
            diameter=16.0,
            grade_id="8.8",
            position=Point3D(x=5.0, y=40.0, z=110.0),
            connected_plates=["PL_support", "PL_loaded"]
        )
        project.bolts.extend([bolt1, bolt2])

        # Welds PL_support to column at edge local X=0
        weld1 = WeldSegment(
            id="W1",
            start=Point3D(x=0.0, y=0.0, z=0.0),
            end=Point3D(x=0.0, y=0.0, z=150.0),
            throat_thickness=6.0,
            connected_plates=["PL_support", "PL_loaded"]
        )
        project.welds.append(weld1)

        m_support = Member(
            id="M_support",
            name="Column Web",
            cross_section_id="IPE200",
            material_id="S275",
            lcs=LocalCoordinateSystem(origin=Point3D(x=0.0, y=0.0, z=0.0)),
            is_bearing=True
        )
        m_loaded = Member(
            id="M_loaded",
            name="Beam Web",
            cross_section_id="IPE200",
            material_id="S275",
            lcs=LocalCoordinateSystem(origin=Point3D(x=10.0, y=0.0, z=0.0)),
            is_bearing=False
        )
        project.members.extend([m_support, m_loaded])

        # Apply Ultimate Limit State shear force (15 kN down)
        uls_shear = MemberLoad(member_id="M_loaded", N=0.0, Vy=0.0, Vz=-15000.0)
        load_case = LoadCase(id="LC1", name="ULS Shear Load Case", member_loads=[uls_shear])
        project.load_cases.append(load_case)

        self.state.set_project(project)
        self.rebuild_model_and_viewport()
        self.log("Loaded Fin-Plate Shear Connection template successfully.")

    # -------------------------------------------------------------
    # MODELING OPERATIONS (Add / Delete)
    # -------------------------------------------------------------
    def on_add_plate(self) -> None:
        project = self.state.project
        if not project:
            return
        idx = len(project.plates) + 1
        plate_id = f"PL_new{idx}"
        while any(p.id == plate_id for p in project.plates):
            idx += 1
            plate_id = f"PL_new{idx}"
            
        mat_id = project.materials[0].id if project.materials else "S235"
        vertices = [
            Point2D(x=0.0, y=0.0),
            Point2D(x=100.0, y=0.0),
            Point2D(x=100.0, y=100.0),
            Point2D(x=0.0, y=100.0)
        ]
        lcs = LocalCoordinateSystem(
            origin=Point3D(x=20.0, y=0.0, z=0.0),
            axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
            axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
            axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
        )
        new_plate = Plate(id=plate_id, thickness=10.0, material_id=mat_id, vertices_2d=vertices, lcs=lcs)
        project.plates.append(new_plate)
        self.log(f"[Modeling] Added new Plate: {plate_id}")
        self.rebuild_model_and_viewport()

    def on_add_bolt(self) -> None:
        project = self.state.project
        if not project:
            return
        idx = len(project.bolts) + 1
        bolt_id = f"B{idx}"
        while any(b.id == bolt_id for b in project.bolts):
            idx += 1
            bolt_id = f"B{idx}"
            
        grade_id = project.bolt_grades[0].id if project.bolt_grades else "8.8"
        connected = [p.id for p in project.plates[:2]] if len(project.plates) >= 2 else []
        
        new_bolt = Bolt(
            id=bolt_id,
            diameter=16.0,
            grade_id=grade_id,
            position=Point3D(x=10.0, y=50.0, z=50.0),
            connected_plates=connected
        )
        project.bolts.append(new_bolt)
        self.log(f"[Modeling] Added new Bolt: {bolt_id}")
        self.rebuild_model_and_viewport()

    def on_add_weld(self) -> None:
        project = self.state.project
        if not project:
            return
        idx = len(project.welds) + 1
        weld_id = f"W{idx}"
        while any(w.id == weld_id for w in project.welds):
            idx += 1
            weld_id = f"W{idx}"
            
        connected = [p.id for p in project.plates[:2]] if len(project.plates) >= 2 else []
        new_weld = WeldSegment(
            id=weld_id,
            start=Point3D(x=0.0, y=0.0, z=0.0),
            end=Point3D(x=0.0, y=0.0, z=150.0),
            throat_thickness=6.0,
            connected_plates=connected
        )
        project.welds.append(new_weld)
        self.log(f"[Modeling] Added new Weld: {weld_id}")
        self.rebuild_model_and_viewport()

    def on_add_load_case(self) -> None:
        project = self.state.project
        if not project:
            return
        idx = len(project.load_cases) + 1
        lc_id = f"LC{idx}"
        while any(lc.id == lc_id for lc in project.load_cases):
            idx += 1
            lc_id = f"LC{idx}"
            
        new_lcase = LoadCase(
            id=lc_id,
            name=f"ULS load case {idx}",
            member_loads=[MemberLoad(member_id="M_loaded", N=0.0, Vy=0.0, Vz=-10000.0)]
        )
        project.load_cases.append(new_lcase)
        self.log(f"[Modeling] Added new Load Case: {lc_id}")
        self.rebuild_model_and_viewport()

    def on_delete_selected_component(self) -> None:
        if not self.state.project or not self.current_editing_type or not self.current_editing_id:
            QMessageBox.warning(self, "Delete Component", "Please select a Plate, Bolt, Weld, or Load case in the connection tree first.")
            return
            
        project = self.state.project
        item_type = self.current_editing_type
        item_id = self.current_editing_id
        
        reply = QMessageBox.question(self, "Confirm Delete", f"Are you sure you want to delete {item_type} '{item_id}'?", QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.No:
            return
            
        if item_type == "plate":
            project.plates = [p for p in project.plates if p.id != item_id]
        elif item_type == "bolt":
            project.bolts = [b for b in project.bolts if b.id != item_id]
        elif item_type == "weld":
            project.welds = [w for w in project.welds if w.id != item_id]
        elif item_type == "load_case":
            project.load_cases = [l for l in project.load_cases if l.id != item_id]
        elif item_type == "material":
            project.materials = [m for m in project.materials if m.id != item_id]
        else:
            QMessageBox.warning(self, "Delete", f"Cannot delete component type '{item_type}'.")
            return
            
        self.log(f"[Modeling] Deleted {item_type}: {item_id}")
        self.current_editing_type = None
        self.current_editing_id = None
        self.clear_property_form()
        
        self.rebuild_model_and_viewport()

    # -------------------------------------------------------------
    # MACROS OPERATIONS (Bolt Grid & Stiffeners)
    # -------------------------------------------------------------
    def on_generate_bolt_grid_macro(self) -> None:
        project = self.state.project
        if not project:
            return
        try:
            rows = int(self.macro_rows.text())
            cols = int(self.macro_cols.text())
            r_space = float(self.macro_row_space.text())
            c_space = float(self.macro_col_space.text())
            start_y = float(self.macro_start_y.text())
            start_z = float(self.macro_start_z.text())
            
            project.bolts = []
            
            for r in range(rows):
                for c in range(cols):
                    by = start_y + c * c_space
                    bz = start_z + r * r_space
                    b_pos = Point3D(x=5.0, y=by, z=bz)
                    bolt = Bolt(
                        id=f"B_grid_{r+1}_{c+1}",
                        diameter=16.0,
                        grade_id="8.8",
                        position=b_pos,
                        connected_plates=["PL_support", "PL_loaded"]
                    )
                    project.bolts.append(bolt)
            self.log(f"[Macro] Generated {rows}x{cols} Bolt Grid.")
            self.rebuild_model_and_viewport()
        except Exception as e:
            QMessageBox.warning(self, "Macro Error", f"Failed to generate bolt grid: {str(e)}")

    def on_generate_stiffeners_macro(self) -> None:
        project = self.state.project
        if not project:
            return
        try:
            thick = float(self.macro_stiff_thick.text())
            width = float(self.macro_stiff_width.text())
            z_pos = float(self.macro_stiff_z.text())
            
            project.plates = [p for p in project.plates if not p.id.startswith("PL_stiff")]
            project.welds = [w for w in project.welds if not w.id.startswith("W_stiff")]
            
            stiff_id = "PL_stiff_1"
            vertices = [
                Point2D(x=0.0, y=10.0),
                Point2D(x=width, y=10.0),
                Point2D(x=width, y=90.0),
                Point2D(x=0.0, y=90.0)
            ]
            lcs = LocalCoordinateSystem(
                origin=Point3D(x=0.0, y=0.0, z=z_pos),
                axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
                axis_y=Vector3D(x=0.0, y=1.0, z=0.0),
                axis_z=Vector3D(x=0.0, y=0.0, z=1.0)
            )
            stiff_plate = Plate(id=stiff_id, thickness=thick, material_id="S235", vertices_2d=vertices, lcs=lcs)
            project.plates.append(stiff_plate)
            
            weld = WeldSegment(
                id="W_stiff_1",
                start=Point3D(x=0.0, y=10.0, z=z_pos),
                end=Point3D(x=0.0, y=90.0, z=z_pos),
                throat_thickness=6.0,
                connected_plates=["PL_support", stiff_id]
            )
            project.welds.append(weld)
            
            self.log(f"[Macro] Generated Stiffener Plate {stiff_id} welded to support plate.")
            self.rebuild_model_and_viewport()
        except Exception as e:
            QMessageBox.warning(self, "Macro Error", f"Failed to generate stiffeners: {str(e)}")

    # -------------------------------------------------------------
    # SCRIPT AUTOMATION OPERATIONS (Python execution console)
    # -------------------------------------------------------------
    def on_script_template_changed(self) -> None:
        text = self.combo_script_templates.currentText()
        if "Circular Flange Splice with Radial Ribs" in text:
            code = """# Circular Flange Splice with Radial Ribs
clear_project()

import numpy as np

# 1. Generate a circular flange plate by polygon approximation
cx, cy, cz = 0.0, 75.0, 75.0
r_outer = 80.0
num_sides = 16
poly_vertices = []
for i in range(num_sides):
    a = i * (2.0 * np.pi / num_sides)
    poly_vertices.append(Point2D(x=r_outer * np.cos(a) + 75.0, y=r_outer * np.sin(a) + 75.0))

pl_flange = Plate(
    id="PL_loaded",
    thickness=12.0,
    material_id="S235",
    vertices_2d=poly_vertices,
    lcs=LocalCoordinateSystem(
        origin=Point3D(x=10.0, y=0.0, z=0.0),
        axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
        axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
        axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
    )
)
project.plates = [p for p in project.plates if p.id != "PL_loaded"]
project.plates.append(pl_flange)

# 2. Place 8 bolts in a circle of radius 60mm
add_bolt_circle(cy=75.0, cz=75.0, radius=60.0, count=8, x=5.0, diameter=16.0, grade="8.8")

# 3. Add 4 radial stiffener ribs (gussets) at 0, 90, 180, 270 deg, welded to PL_support
for idx, angle_deg in enumerate([0, 90, 180, 270]):
    angle = np.radians(angle_deg)
    c = np.cos(angle)
    s = np.sin(angle)
    
    # LCS for rib: local x goes radially outward, local y goes along global X (perpendicular to plate)
    # Local z goes along theta-direction (thickness direction)
    rib_lcs = LocalCoordinateSystem(
        origin=Point3D(x=0.0, y=75.0 + 30.0*c, z=75.0 + 30.0*s),
        axis_x=Vector3D(x=0.0, y=c, z=s),      # Radial direction
        axis_y=Vector3D(x=1.0, y=0.0, z=0.0),    # Out-of-plane direction
        axis_z=Vector3D(x=0.0, y=-s, z=c)      # Circumferential direction
    )
    
    rib_vertices = [
        Point2D(x=0.0, y=0.0),
        Point2D(x=35.0, y=0.0),
        Point2D(x=35.0, y=30.0),
        Point2D(x=0.0, y=30.0)
    ]
    
    rib_id = f"PL_rib_{idx+1}"
    rib_plate = Plate(
        id=rib_id,
        thickness=10.0,
        material_id="S235",
        vertices_2d=rib_vertices,
        lcs=rib_lcs
    )
    project.plates.append(rib_plate)
    
    # Weld rib to support plate along bottom edge (y = 0 in local LCS)
    add_weld(
        id=f"W_rib_{idx+1}",
        start_x=0.0, start_y=75.0 + 30.0*c, start_z=75.0 + 30.0*s,
        end_x=0.0, end_y=75.0 + 65.0*c, end_z=75.0 + 65.0*s,
        thickness=6.0,
        connected_plates=["PL_support", rib_id]
    )

print("Circular Flange Splice with 8 bolts and 4 radial ribs generated successfully.")
"""
            self.script_editor.setPlainText(code)
        elif "Truss Gusset Plate with Bracing Members" in text:
            code = """# Truss Bracing Gusset Plate Template
clear_project()

import numpy as np

# 1. Add a rectangular Gusset Plate welded to the support
# Gusset plate: 150mm wide, 150mm high, 12mm thick
# Positioned at X=10.0 (offset), centered at Y=75, Z=75
gusset_vertices = [
    Point2D(x=0.0, y=0.0),
    Point2D(x=150.0, y=0.0),
    Point2D(x=150.0, y=150.0),
    Point2D(x=0.0, y=150.0)
]
gusset_lcs = LocalCoordinateSystem(
    origin=Point3D(x=10.0, y=0.0, z=0.0),
    axis_x=Vector3D(x=0.0, y=1.0, z=0.0), # local x along global Y
    axis_y=Vector3D(x=0.0, y=0.0, z=1.0), # local y along global Z
    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
)
gusset_plate = Plate(
    id="PL_gusset",
    thickness=12.0,
    material_id="S235",
    vertices_2d=gusset_vertices,
    lcs=gusset_lcs
)
project.plates.append(gusset_plate)

# Weld gusset plate to support plate (PL_support is at X=0, gusset is at X=10)
add_weld(
    id="W_gusset",
    start_x=10.0, start_y=0.0, start_z=0.0,
    end_x=10.0, end_y=150.0, end_z=0.0,
    thickness=8.0,
    connected_plates=["PL_support", "PL_gusset"]
)

# 2. Add diagonal brace member 1 (at +30 degrees)
angle_1 = np.radians(30.0)
c1, s1 = np.cos(angle_1), np.sin(angle_1)
brace1_lcs = LocalCoordinateSystem(
    origin=Point3D(x=20.0, y=75.0, z=75.0),
    axis_x=Vector3D(x=0.0, y=c1, z=s1),   # Directed along +30 deg line
    axis_y=Vector3D(x=0.0, y=-s1, z=c1),  # Perpendicular
    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
)
brace1_vertices = [
    Point2D(x=0.0, y=-20.0),
    Point2D(x=100.0, y=-20.0),
    Point2D(x=100.0, y=20.0),
    Point2D(x=0.0, y=20.0)
]
brace1 = Plate(
    id="PL_brace_1",
    thickness=10.0,
    material_id="S235",
    vertices_2d=brace1_vertices,
    lcs=brace1_lcs
)
project.plates.append(brace1)

# Add 2 bolts connecting brace 1 to the gusset plate (located along the brace centerline local Y=0)
add_bolt("B_brace1_1", x=15.0, y=75.0 + 30.0*c1, z=75.0 + 30.0*s1, diameter=16.0, grade="8.8", connected_plates=["PL_gusset", "PL_brace_1"])
add_bolt("B_brace1_2", x=15.0, y=75.0 + 70.0*c1, z=75.0 + 70.0*s1, diameter=16.0, grade="8.8", connected_plates=["PL_gusset", "PL_brace_1"])

# 3. Add diagonal brace member 2 (at -30 degrees)
angle_2 = np.radians(-30.0)
c2, s2 = np.cos(angle_2), np.sin(angle_2)
brace2_lcs = LocalCoordinateSystem(
    origin=Point3D(x=20.0, y=75.0, z=75.0),
    axis_x=Vector3D(x=0.0, y=c2, z=s2),
    axis_y=Vector3D(x=0.0, y=-s2, z=c2),
    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
)
brace2 = Plate(
    id="PL_brace_2",
    thickness=10.0,
    material_id="S235",
    vertices_2d=brace1_vertices,
    lcs=brace2_lcs
)
project.plates.append(brace2)

add_bolt("B_brace2_1", x=15.0, y=75.0 + 30.0*c2, z=75.0 + 30.0*s2, diameter=16.0, grade="8.8", connected_plates=["PL_gusset", "PL_brace_2"])
add_bolt("B_brace2_2", x=15.0, y=75.0 + 70.0*c2, z=75.0 + 70.0*s2, diameter=16.0, grade="8.8", connected_plates=["PL_gusset", "PL_brace_2"])

# Add Member reference for solver loads
project.members = [m for m in project.members if m.id not in ["M_brace_1", "M_brace_2"]]
project.members.append(Member(id="M_brace_1", name="Diagonal Brace 1", cross_section_id="L40x4", material_id="S235", lcs=brace1_lcs, is_bearing=False))
project.members.append(Member(id="M_brace_2", name="Diagonal Brace 2", cross_section_id="L40x4", material_id="S235", lcs=brace2_lcs, is_bearing=False))

# Update member loads for ultimate load case
project.load_cases = []
lcase = LoadCase(id="LC1", name="Wind Brace Tension/Compression")
lcase.member_loads.append(MemberLoad(member_id="M_brace_1", N=-30000.0, Vy=0.0, Vz=0.0))
lcase.member_loads.append(MemberLoad(member_id="M_brace_2", N=20000.0, Vy=0.0, Vz=0.0))
project.load_cases.append(lcase)

print("Truss Gusset Plate connection generated successfully with 2 diagonal brace plates.")
"""
            self.script_editor.setPlainText(code)
        elif "Gusset Plate with Bevel Cut and Auto-Welds" in text:
            code = """# Gusset Plate with Bevel Cut and Auto-Welds Template
clear_project()

import numpy as np

# 1. Add a rectangular Gusset Plate welded to the support
# Gusset plate: 200mm wide, 200mm high, 12mm thick
# Positioned at X=10.0 (offset), centered at Y=0, Z=0 in its local space
gusset_vertices = [
    Point2D(x=0.0, y=0.0),
    Point2D(x=200.0, y=0.0),
    Point2D(x=200.0, y=200.0),
    Point2D(x=0.0, y=200.0)
]
gusset_lcs = LocalCoordinateSystem(
    origin=Point3D(x=10.0, y=0.0, z=0.0),
    axis_x=Vector3D(x=0.0, y=1.0, z=0.0), # local x along global Y
    axis_y=Vector3D(x=0.0, y=0.0, z=1.0), # local y along global Z
    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
)
gusset_plate = Plate(
    id="PL_gusset",
    thickness=12.0,
    material_id="S235",
    vertices_2d=gusset_vertices,
    lcs=gusset_lcs
)
project.plates.append(gusset_plate)

# Weld gusset plate to support plate (PL_support is at X=0)
add_weld(
    id="W_gusset",
    start_x=10.0, start_y=0.0, start_z=0.0,
    end_x=10.0, end_y=200.0, end_z=0.0,
    thickness=8.0,
    connected_plates=["PL_support", "PL_gusset"]
)

# 2. Add an intersecting diagonal brace plate perpendicular to the gusset plate
# Plate 2 dimensions: 100mm wide, 80mm high, 10mm thick
# Positioned touching/intersecting the gusset plate
brace_lcs = LocalCoordinateSystem(
    origin=Point3D(x=5.0, y=50.0, z=50.0),
    axis_x=Vector3D(x=1.0, y=0.0, z=0.0),
    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
    axis_z=Vector3D(x=0.0, y=1.0, z=0.0)
)
brace_vertices = [
    Point2D(x=0.0, y=0.0),
    Point2D(x=100.0, y=0.0),
    Point2D(x=100.0, y=80.0),
    Point2D(x=0.0, y=80.0)
]
brace_plate = Plate(
    id="PL_brace",
    thickness=10.0,
    material_id="S235",
    vertices_2d=brace_vertices,
    lcs=brace_lcs
)
project.plates.append(brace_plate)

# 3. Perform a Bevel Cut on the Gusset Plate in 3D space
# The cutting plane passes through global (10.0, 150.0, 150.0) with normal (0.0, -1.0, -1.0)
cut_plate("PL_gusset", px=10.0, py=150.0, pz=150.0, nx=0.0, ny=-1.0, nz=-1.0)

# 4. Perform Auto-Weld intersection detection
# This detects the intersection line segment and places a weld along it
auto_weld("PL_gusset", "PL_brace", "W_auto_brace", thickness=6.0)

print("Gusset plate connection with bevel cut and auto-welds generated successfully.")
"""
            self.script_editor.setPlainText(code)

    def on_execute_python_script(self) -> None:
        """Executes the custom Python script in the console editor with dynamic output redirection and API helper context."""
        if not self.state.project:
            return
            
        import io
        import traceback
        from contextlib import redirect_stdout, redirect_stderr
        
        script_code = self.script_editor.toPlainText()
        self.script_terminal.clear()
        self.script_terminal.append("⚡ Initializing Execution Context...")
        self.log("\n--- Executing Python Automation Script ---")
        
        # Define high-level API helper functions
        def clear_project():
            self.state.project.bolts = []
            self.state.project.welds = []
            self.state.project.plates = [p for p in self.state.project.plates if p.id in ["PL_support", "PL_loaded"]]
            self.log("[API] Cleared auxiliary components.")
            print("[API] Cleared auxiliary components.")

        def add_plate(id, thickness, w, h, x=0.0, y=0.0, z=0.0, axis_x=(1.0, 0.0, 0.0), axis_y=(0.0, 1.0, 0.0), material="S235"):
            vertices = [Point2D(x=0.0, y=0.0), Point2D(x=w, y=0.0), Point2D(x=w, y=h), Point2D(x=0.0, y=h)]
            ax = Vector3D(x=axis_x[0], y=axis_x[1], z=axis_x[2])
            ay = Vector3D(x=axis_y[0], y=axis_y[1], z=axis_y[2])
            az_x = axis_x[1]*axis_y[2] - axis_x[2]*axis_y[1]
            az_y = axis_x[2]*axis_y[0] - axis_x[0]*axis_y[2]
            az_z = axis_x[0]*axis_y[1] - axis_x[1]*axis_y[0]
            az = Vector3D(x=az_x, y=az_y, z=az_z)
            
            lcs = LocalCoordinateSystem(origin=Point3D(x=x, y=y, z=z), axis_x=ax, axis_y=ay, axis_z=az)
            p = Plate(id=id, thickness=thickness, material_id=material, vertices_2d=vertices, lcs=lcs)
            self.state.project.plates = [pl for pl in self.state.project.plates if pl.id != id]
            self.state.project.plates.append(p)
            print(f"[API] Added plate '{id}' ({w}x{h}x{thickness}mm) at ({x}, {y}, {z}).")
            return p

        def add_bolt(id, x, y, z, diameter=16.0, grade="8.8", connected_plates=None):
            if connected_plates is None:
                connected_plates = [p.id for p in self.state.project.plates[:2]]
            b = Bolt(id=id, diameter=diameter, grade_id=grade, position=Point3D(x=x, y=y, z=z), connected_plates=connected_plates)
            self.state.project.bolts = [bt for bt in self.state.project.bolts if bt.id != id]
            self.state.project.bolts.append(b)
            print(f"[API] Added bolt '{id}' (d={diameter}mm, grade={grade}) at ({x}, {y}, {z}).")
            return b

        def add_bolt_grid(start_y, start_z, rows, cols, dy, dz, x=5.0, diameter=16.0, grade="8.8", connected_plates=None):
            if connected_plates is None:
                connected_plates = [p.id for p in self.state.project.plates[:2]]
            bolts_added = []
            for r in range(rows):
                for c in range(cols):
                    by = start_y + c * dy
                    bz = start_z + r * dz
                    bid = f"B_grid_{r+1}_{c+1}"
                    bolt = add_bolt(bid, x, by, bz, diameter, grade, connected_plates)
                    bolts_added.append(bolt)
            print(f"[API] Added bolt grid {rows}x{cols} at Y={start_y}, Z={start_z}.")
            return bolts_added

        def add_bolt_circle(cy, cz, radius, count, x=5.0, diameter=16.0, grade="8.8", connected_plates=None):
            if connected_plates is None:
                connected_plates = [p.id for p in self.state.project.plates[:2]]
            bolts_added = []
            for i in range(count):
                angle = i * (2.0 * np.pi / count)
                by = cy + radius * np.cos(angle)
                bz = cz + radius * np.sin(angle)
                bid = f"B_circle_{i+1}"
                bolt = add_bolt(bid, x, by, bz, diameter, grade, connected_plates)
                bolts_added.append(bolt)
            print(f"[API] Added circular bolt group ({count} bolts) at radius {radius}mm.")
            return bolts_added

        def add_weld(id, start_x, start_y, start_z, end_x, end_y, end_z, thickness=6.0, connected_plates=None):
            if connected_plates is None:
                connected_plates = [p.id for p in self.state.project.plates[:2]]
            w = WeldSegment(id=id, start=Point3D(x=start_x, y=start_y, z=start_z), end=Point3D(x=end_x, y=end_y, z=end_z), throat_thickness=thickness, connected_plates=connected_plates)
            self.state.project.welds = [wd for wd in self.state.project.welds if wd.id != id]
            self.state.project.welds.append(w)
            print(f"[API] Added weld '{id}' (throat={thickness}mm) from ({start_x}, {start_y}, {start_z}) to ({end_x}, {end_y}, {end_z}).")
            return w

        def cut_plate(plate_id, px, py, pz, nx, ny, nz):
            matched_plates = [p for p in self.state.project.plates if p.id == plate_id]
            if not matched_plates:
                raise SteelJointError(f"Plate with ID '{plate_id}' not found for cutting.")
            plate = matched_plates[0]
            from steeljoint.geometry.operations import cut_plate_by_plane
            cut_plate_by_plane(plate, Point3D(x=px, y=py, z=pz), Vector3D(x=nx, y=ny, z=nz))
            print(f"[API] Cut plate '{plate_id}' using plane at ({px}, {py}, {pz}) with normal ({nx}, {ny}, {nz}).")

        def auto_weld(plate1_id, plate2_id, weld_id, thickness=6.0):
            matched1 = [p for p in self.state.project.plates if p.id == plate1_id]
            matched2 = [p for p in self.state.project.plates if p.id == plate2_id]
            if not matched1:
                raise SteelJointError(f"Plate 1 with ID '{plate1_id}' not found for auto-weld.")
            if not matched2:
                raise SteelJointError(f"Plate 2 with ID '{plate2_id}' not found for auto-weld.")
            from steeljoint.geometry.operations import auto_weld_plates
            weld = auto_weld_plates(matched1[0], matched2[0], weld_id, thickness)
            if weld:
                self.state.project.welds = [wd for wd in self.state.project.welds if wd.id != weld_id]
                self.state.project.welds.append(weld)
                print(f"[API] Added auto-weld '{weld_id}' (thickness={thickness}mm) connecting '{plate1_id}' and '{plate2_id}'.")
                return weld
            else:
                print(f"[API] Auto-weld: No physical intersection/overlap found between '{plate1_id}' and '{plate2_id}'.")
                return None
            
        context = {
            "project": self.state.project,
            "Point2D": Point2D,
            "Point3D": Point3D,
            "Vector3D": Vector3D,
            "LocalCoordinateSystem": LocalCoordinateSystem,
            "Plate": Plate,
            "Bolt": Bolt,
            "WeldSegment": WeldSegment,
            "MaterialSteel": MaterialSteel,
            "BoltGrade": BoltGrade,
            "Member": Member,
            "LoadCase": LoadCase,
            "MemberLoad": MemberLoad,
            "np": np,
            "clear_project": clear_project,
            "add_plate": add_plate,
            "add_bolt": add_bolt,
            "add_bolt_grid": add_bolt_grid,
            "add_bolt_circle": add_bolt_circle,
            "add_weld": add_weld,
            "cut_plate": cut_plate,
            "auto_weld": auto_weld
        }
        
        f_out = io.StringIO()
        f_err = io.StringIO()
        
        try:
            with redirect_stdout(f_out), redirect_stderr(f_err):
                exec(script_code, {}, context)
                
            stdout_str = f_out.getvalue()
            stderr_str = f_err.getvalue()
            
            if stdout_str:
                self.script_terminal.append(stdout_str)
                self.log(stdout_str)
            if stderr_str:
                self.script_terminal.append(f"<font color='#f87171'>{stderr_str}</font>")
                self.log(f"[Script Error] {stderr_str}")
                
            # Sync, rebuild mesh, clear solver results, refresh tree and viewport
            self.rebuild_model_and_viewport()
            self.script_terminal.append("\n🟢 --- Script Finished Successfully ---")
            self.log("[Script Success] Automation script completed successfully. Geometry rebuilt.")
            QMessageBox.information(self, "Script Automation", "Python script executed successfully. Connection geometry updated.")
        except Exception as e:
            trace_str = traceback.format_exc()
            self.script_terminal.append(f"<font color='#f87171'>{trace_str}</font>")
            self.log(f"[Script Error] Execution failed:\n{trace_str}")
            QMessageBox.critical(self, "Script Automation Error", f"Python automation script failed to run:\n{str(e)}")

    def on_import_python_script(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import Python Script", "", "Python Files (*.py);;All Files (*)")
        if path:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    self.script_editor.setPlainText(f.read())
                self.log(f"[Script] Imported script from {path}")
            except Exception as e:
                QMessageBox.warning(self, "Import Error", f"Failed to load file: {str(e)}")

    def on_export_python_script(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export Python Script", "", "Python Files (*.py);;All Files (*)")
        if path:
            try:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(self.script_editor.toPlainText())
                self.log(f"[Script] Exported script to {path}")
            except Exception as e:
                QMessageBox.warning(self, "Export Error", f"Failed to save file: {str(e)}")

    def on_view_sdk_guide(self) -> None:
        guide = """SteelJoint CBFEM Pro — Python Scripting SDK

Available Helper Functions:
1. clear_project()
   - Clears all bolts, welds, and custom plates.
2. add_plate(id, thickness, w, h, x=0, y=0, z=0, axis_x=(1,0,0), axis_y=(0,1,0), material="S235")
   - Generates a rectangular plate of size w x h.
3. add_bolt(id, x, y, z, diameter=16, grade="8.8", connected_plates=None)
   - Generates a bolt connecting plates.
4. add_bolt_grid(start_y, start_z, rows, cols, dy, dz, x=5.0, diameter=16, grade="8.8", connected_plates=None)
   - Generates a row/column grid of bolts.
5. add_bolt_circle(cy, cz, radius, count, x=5.0, diameter=16, grade="8.8", connected_plates=None)
   - Generates a circle of bolts.
6. add_weld(id, start_x, start_y, start_z, end_x, end_y, end_z, thickness=6, connected_plates=None)
   - Generates a weld segment between plates.
7. cut_plate(plate_id, px, py, pz, nx, ny, nz)
   - Performs a bevel plane cut on a plate in 3D space.
8. auto_weld(plate1_id, plate2_id, weld_id, thickness=6.0)
   - Detects the intersection line segment of two plates and adds a weld segment.

Example:
clear_project()
add_plate("PL_extra", 10, 80, 150, x=15)
cut_plate("PL_extra", px=15.0, py=40.0, pz=75.0, nx=0.0, ny=-1.0, nz=0.0)
auto_weld("PL_support", "PL_extra", "W_auto_extra")
"""
        QMessageBox.information(self, "Python SDK Helper Guide", guide)

    def on_generate_fin_plate_macro(self) -> None:
        project = self.state.project
        if not project:
            return
        try:
            h = float(self.macro_fin_h.text())
            w = float(self.macro_fin_w.text())
            t_fin = float(self.macro_fin_t.text())
            n_bolts = int(self.macro_fin_bolts.text())
            weld_throat = float(self.macro_fin_weld.text())
            
            # Clear old elements
            project.plates = []
            project.bolts = []
            project.welds = []
            
            # 1. Column Flange (Support Plate)
            support_vertices = [Point2D(x=0.0, y=0.0), Point2D(x=120.0, y=0.0), Point2D(x=120.0, y=200.0), Point2D(x=0.0, y=200.0)]
            pl_support = Plate(
                id="PL_support",
                thickness=12.0,
                material_id="S235",
                vertices_2d=support_vertices,
                lcs=LocalCoordinateSystem(
                    origin=Point3D(x=0.0, y=0.0, z=0.0),
                    axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
                )
            )
            project.plates.append(pl_support)
            
            # 2. Fin Plate (Welded to Column)
            fin_vertices = [Point2D(x=0.0, y=0.0), Point2D(x=w, y=0.0), Point2D(x=w, y=h), Point2D(x=0.0, y=h)]
            pl_fin = Plate(
                id="PL_fin",
                thickness=t_fin,
                material_id="S235",
                vertices_2d=fin_vertices,
                lcs=LocalCoordinateSystem(
                    origin=Point3D(x=10.0, y=60.0 - w/2.0, z=100.0 - h/2.0),
                    axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
                )
            )
            project.plates.append(pl_fin)
            
            # 3. Beam Web (Loaded Plate)
            pl_loaded = Plate(
                id="PL_loaded",
                thickness=10.0,
                material_id="S235",
                vertices_2d=fin_vertices,
                lcs=LocalCoordinateSystem(
                    origin=Point3D(x=20.0, y=60.0 - w/2.0, z=100.0 - h/2.0),
                    axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
                )
            )
            project.plates.append(pl_loaded)
            
            # 4. Weld
            weld = WeldSegment(
                id="W_fin_support",
                start=Point3D(x=10.0, y=60.0 - w/2.0, z=100.0 - h/2.0),
                end=Point3D(x=10.0, y=60.0 - w/2.0, z=100.0 + h/2.0),
                throat_thickness=weld_throat,
                connected_plates=["PL_support", "PL_fin"]
            )
            project.welds.append(weld)
            
            # 5. Bolts
            z_start = 100.0 - h/2.0 + 25.0
            z_end = 100.0 + h/2.0 - 25.0
            z_coords = np.linspace(z_start, z_end, n_bolts) if n_bolts > 1 else [100.0]
            
            for idx, z_val in enumerate(z_coords):
                b = Bolt(
                    id=f"B_fin_{idx+1}",
                    diameter=16.0,
                    grade_id="8.8",
                    position=Point3D(x=15.0, y=60.0, z=z_val),
                    connected_plates=["PL_fin", "PL_loaded"]
                )
                project.bolts.append(b)
                
            self.log(f"[Macro] Generated Fin Plate Connection: {h}x{w}x{t_fin}mm with {n_bolts} bolts.")
            self.rebuild_model_and_viewport()
        except Exception as e:
            QMessageBox.warning(self, "Macro Error", f"Failed to generate fin plate: {str(e)}")

    def on_generate_base_plate_macro(self) -> None:
        project = self.state.project
        if not project:
            return
        try:
            w_y = float(self.macro_bp_w_y.text())
            w_z = float(self.macro_bp_w_z.text())
            t_bp = float(self.macro_bp_t.text())
            gauge_y = float(self.macro_bp_gauge.text())
            pitch_z = float(self.macro_bp_pitch.text())
            dia = float(self.macro_bp_dia.text())
            
            # Clear old elements
            project.plates = []
            project.bolts = []
            project.welds = []
            
            supp_w = w_y + 100.0
            supp_h = w_z + 100.0
            support_vertices = [Point2D(x=0.0, y=0.0), Point2D(x=supp_w, y=0.0), Point2D(x=supp_w, y=supp_h), Point2D(x=0.0, y=supp_h)]
            pl_support = Plate(
                id="PL_support",
                thickness=30.0,
                material_id="S235",
                vertices_2d=support_vertices,
                lcs=LocalCoordinateSystem(
                    origin=Point3D(x=0.0, y=0.0, z=0.0),
                    axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
                )
            )
            project.plates.append(pl_support)
            
            # Base Plate at X=20
            bp_vertices = [Point2D(x=0.0, y=0.0), Point2D(x=w_y, y=0.0), Point2D(x=w_y, y=w_z), Point2D(x=0.0, y=w_z)]
            pl_bp = Plate(
                id="PL_loaded",
                thickness=t_bp,
                material_id="S235",
                vertices_2d=bp_vertices,
                lcs=LocalCoordinateSystem(
                    origin=Point3D(x=20.0, y=50.0, z=50.0),
                    axis_x=Vector3D(x=0.0, y=1.0, z=0.0),
                    axis_y=Vector3D(x=0.0, y=0.0, z=1.0),
                    axis_z=Vector3D(x=1.0, y=0.0, z=0.0)
                )
            )
            project.plates.append(pl_bp)
            
            cy = 50.0 + w_y/2.0
            cz = 50.0 + w_z/2.0
            
            anchor_positions = [
                Point3D(x=10.0, y=cy - gauge_y/2.0, z=cz - pitch_z/2.0),
                Point3D(x=10.0, y=cy + gauge_y/2.0, z=cz - pitch_z/2.0),
                Point3D(x=10.0, y=cy - gauge_y/2.0, z=cz + pitch_z/2.0),
                Point3D(x=10.0, y=cy + gauge_y/2.0, z=cz + pitch_z/2.0)
            ]
            
            for idx, pos in enumerate(anchor_positions):
                b = Bolt(
                    id=f"B_anchor_{idx+1}",
                    diameter=dia,
                    grade_id="8.8",
                    position=pos,
                    connected_plates=["PL_support", "PL_loaded"]
                )
                project.bolts.append(b)
                
            # Welds for column shape foot-print
            flange_w = 100.0
            flange_dist = 140.0
            
            # Left flange weld
            project.welds.append(WeldSegment(
                id="W_bp_flange1",
                start=Point3D(x=20.0, y=cy - flange_w/2.0, z=cz - flange_dist/2.0),
                end=Point3D(x=20.0, y=cy + flange_w/2.0, z=cz - flange_dist/2.0),
                throat_thickness=6.0,
                connected_plates=["PL_support", "PL_loaded"]
            ))
            # Right flange weld
            project.welds.append(WeldSegment(
                id="W_bp_flange2",
                start=Point3D(x=20.0, y=cy - flange_w/2.0, z=cz + flange_dist/2.0),
                end=Point3D(x=20.0, y=cy + flange_w/2.0, z=cz + flange_dist/2.0),
                throat_thickness=6.0,
                connected_plates=["PL_support", "PL_loaded"]
            ))
            # Web weld
            project.welds.append(WeldSegment(
                id="W_bp_web",
                start=Point3D(x=20.0, y=cy, z=cz - flange_dist/2.0 + 10.0),
                end=Point3D(x=20.0, y=cy, z=cz + flange_dist/2.0 - 10.0),
                throat_thickness=6.0,
                connected_plates=["PL_support", "PL_loaded"]
            ))
            
            self.log(f"[Macro] Generated Base Plate & Anchors: {w_y}x{w_z}x{t_bp}mm with 4 anchors.")
            self.rebuild_model_and_viewport()
        except Exception as e:
            QMessageBox.warning(self, "Macro Error", f"Failed to generate base plate: {str(e)}")

    # -------------------------------------------------------------
    # PROJECT TREE & PROPERTY BINDINGS
    # -------------------------------------------------------------
    def populate_project_tree(self) -> None:
        self.tree_model.clear()
        project = self.state.project
        if not project:
            return

        root_item = self.tree_model.invisibleRootItem()
        
        proj_item = QStandardItem(f"📁 Project: {project.name}")
        proj_item.setEditable(False)
        root_item.appendRow(proj_item)

        # Analysis settings node
        settings_item = QStandardItem("⚙️ Analysis Settings")
        settings_item.setData("analysis_settings", Qt.UserRole)
        settings_item.setData("settings", Qt.UserRole + 1)
        proj_item.appendRow(settings_item)

        # Materials
        mat_node = QStandardItem("🎨 Materials")
        for mat in project.materials:
            item = QStandardItem(f"{mat.id} ({mat.name})")
            item.setData(mat.id, Qt.UserRole)
            item.setData("material", Qt.UserRole + 1)
            mat_node.appendRow(item)
        proj_item.appendRow(mat_node)

        # Plates
        plate_node = QStandardItem("📄 Plates")
        for plate in project.plates:
            item = QStandardItem(f"{plate.id} ({plate.thickness} mm)")
            item.setData(plate.id, Qt.UserRole)
            item.setData("plate", Qt.UserRole + 1)
            plate_node.appendRow(item)
        proj_item.appendRow(plate_node)

        # Bolts
        bolt_node = QStandardItem("🔩 Bolts")
        for bolt in project.bolts:
            item = QStandardItem(f"{bolt.id} (d={bolt.diameter} mm)")
            item.setData(bolt.id, Qt.UserRole)
            item.setData("bolt", Qt.UserRole + 1)
            bolt_node.appendRow(item)
        proj_item.appendRow(bolt_node)

        # Welds
        weld_node = QStandardItem("〰️ Welds")
        for weld in project.welds:
            item = QStandardItem(f"{weld.id} (a={weld.throat_thickness} mm)")
            item.setData(weld.id, Qt.UserRole)
            item.setData("weld", Qt.UserRole + 1)
            weld_node.appendRow(item)
        proj_item.appendRow(weld_node)

        # Loads
        load_node = QStandardItem("⚡ Load Cases")
        for lc in project.load_cases:
            item = QStandardItem(f"{lc.id} ({lc.name})")
            item.setData(lc.id, Qt.UserRole)
            item.setData("load_case", Qt.UserRole + 1)
            load_node.appendRow(item)
        proj_item.appendRow(load_node)

        self.tree_view.expandAll()

    def on_tree_item_clicked(self, index) -> None:
        """Handles selection in the project tree view to display element properties."""
        item = self.tree_model.itemFromIndex(index)
        if not item or not self.state.project:
            return
        
        item_id = item.data(Qt.UserRole)
        item_type = item.data(Qt.UserRole + 1)

        self.current_editing_type = item_type
        self.current_editing_id = item_id

        # Clear active widgets and clear form layout
        self.active_widgets.clear()
        self.clear_property_form()

        if not item_type:
            return

        project = self.state.project

        # Build dynamic fields based on type
        if item_type == "settings":
            self.prop_form.addRow(QLabel("Solver Settings"), QLabel(""))
            
            mesh_edit = QLineEdit(f"{self.state.mesh_size}")
            steps_edit = QLineEdit(f"{self.state.max_steps}")
            iters_edit = QLineEdit(f"{self.state.max_iterations}")
            tol_edit = QLineEdit(f"{self.state.conv_tol}")
            h_edit = QLineEdit(f"{self.state.hardening_h}")
            
            mesh_edit.editingFinished.connect(self.save_current_properties)
            steps_edit.editingFinished.connect(self.save_current_properties)
            iters_edit.editingFinished.connect(self.save_current_properties)
            tol_edit.editingFinished.connect(self.save_current_properties)
            h_edit.editingFinished.connect(self.save_current_properties)
            
            self.prop_form.addRow("Mesh Size (mm):", mesh_edit)
            self.prop_form.addRow("Max Load Steps:", steps_edit)
            self.prop_form.addRow("Max Iterations:", iters_edit)
            self.prop_form.addRow("Conv Tolerance:", tol_edit)
            self.prop_form.addRow("Hardening H (MPa):", h_edit)
            
            self.active_widgets["mesh_size"] = mesh_edit
            self.active_widgets["max_steps"] = steps_edit
            self.active_widgets["max_iterations"] = iters_edit
            self.active_widgets["conv_tol"] = tol_edit
            self.active_widgets["hardening_h"] = h_edit

        elif item_type == "plate":
            plate = next(p for p in project.plates if p.id == item_id)
            self.prop_form.addRow("ID:", QLabel(plate.id))
            
            thickness_edit = QLineEdit(f"{plate.thickness}")
            thickness_edit.editingFinished.connect(self.save_current_properties)
            self.prop_form.addRow("Thickness (mm):", thickness_edit)
            self.active_widgets["thickness"] = thickness_edit
            
            material_combo = QComboBox()
            for m in project.materials:
                material_combo.addItem(m.id)
            material_combo.setCurrentText(plate.material_id)
            material_combo.currentIndexChanged.connect(self.save_current_properties)
            self.prop_form.addRow("Material:", material_combo)
            self.active_widgets["material_id"] = material_combo

        elif item_type == "bolt":
            bolt = next(b for b in project.bolts if b.id == item_id)
            self.prop_form.addRow("ID:", QLabel(bolt.id))
            
            diameter_combo = QComboBox()
            diameter_combo.addItems(["12.0", "16.0", "20.0", "24.0", "30.0"])
            diameter_combo.setCurrentText(f"{bolt.diameter}")
            diameter_combo.currentIndexChanged.connect(self.save_current_properties)
            self.prop_form.addRow("Diameter (mm):", diameter_combo)
            self.active_widgets["diameter"] = diameter_combo
            
            grade_combo = QComboBox()
            for bg in project.bolt_grades:
                grade_combo.addItem(bg.id)
            grade_combo.setCurrentText(bolt.grade_id)
            grade_combo.currentIndexChanged.connect(self.save_current_properties)
            self.prop_form.addRow("Grade:", grade_combo)
            self.active_widgets["grade_id"] = grade_combo
            
            hole_combo = QComboBox()
            hole_combo.addItems(["Standard", "Oversized", "Slotted"])
            hole_combo.setCurrentText(bolt.hole_type.value if hasattr(bolt.hole_type, 'value') else str(bolt.hole_type))
            hole_combo.currentIndexChanged.connect(self.save_current_properties)
            self.prop_form.addRow("Hole Type:", hole_combo)
            self.active_widgets["hole_type"] = hole_combo
            
            # Position coordinates
            px_edit = QLineEdit(f"{bolt.position.x}")
            py_edit = QLineEdit(f"{bolt.position.y}")
            pz_edit = QLineEdit(f"{bolt.position.z}")
            px_edit.editingFinished.connect(self.save_current_properties)
            py_edit.editingFinished.connect(self.save_current_properties)
            pz_edit.editingFinished.connect(self.save_current_properties)
            self.prop_form.addRow("Pos X (mm):", px_edit)
            self.prop_form.addRow("Pos Y (mm):", py_edit)
            self.prop_form.addRow("Pos Z (mm):", pz_edit)
            self.active_widgets["pos_x"] = px_edit
            self.active_widgets["pos_y"] = py_edit
            self.active_widgets["pos_z"] = pz_edit

        elif item_type == "weld":
            weld = next(w for w in project.welds if w.id == item_id)
            self.prop_form.addRow("ID:", QLabel(weld.id))
            
            throat_edit = QLineEdit(f"{weld.throat_thickness}")
            throat_edit.editingFinished.connect(self.save_current_properties)
            self.prop_form.addRow("Throat a (mm):", throat_edit)
            self.active_widgets["throat_thickness"] = throat_edit
            
            self.prop_form.addRow("Plates Joined:", QLabel(", ".join(weld.connected_plates)))

        elif item_type == "material":
            mat = next(m for m in project.materials if m.id == item_id)
            self.prop_form.addRow("ID:", QLabel(mat.id))
            
            fy_edit = QLineEdit(f"{mat.fy}")
            fu_edit = QLineEdit(f"{mat.fu}")
            E_edit = QLineEdit(f"{mat.E}")
            fy_edit.editingFinished.connect(self.save_current_properties)
            fu_edit.editingFinished.connect(self.save_current_properties)
            E_edit.editingFinished.connect(self.save_current_properties)
            self.prop_form.addRow("Yield fy (MPa):", fy_edit)
            self.prop_form.addRow("Ultimate fu (MPa):", fu_edit)
            self.prop_form.addRow("Elastic E (MPa):", E_edit)
            self.active_widgets["fy"] = fy_edit
            self.active_widgets["fu"] = fu_edit
            self.active_widgets["E"] = E_edit

        elif item_type == "load_case":
            lc = next(l for l in project.load_cases if l.id == item_id)
            self.prop_form.addRow("ID:", QLabel(lc.id))
            self.prop_form.addRow("Name:", QLabel(lc.name))
            
            for ml in lc.member_loads:
                self.prop_form.addRow(QLabel(f"Member Load: {ml.member_id}"), QLabel(""))
                
                n_edit = QLineEdit(f"{ml.N}")
                vy_edit = QLineEdit(f"{ml.Vy}")
                vz_edit = QLineEdit(f"{ml.Vz}")
                
                n_edit.editingFinished.connect(self.save_current_properties)
                vy_edit.editingFinished.connect(self.save_current_properties)
                vz_edit.editingFinished.connect(self.save_current_properties)
                
                self.prop_form.addRow("  Axial N (N):", n_edit)
                self.prop_form.addRow("  Shear Vy (N):", vy_edit)
                self.prop_form.addRow("  Shear Vz (N):", vz_edit)
                
                self.active_widgets[f"load_{ml.member_id}_N"] = n_edit
                self.active_widgets[f"load_{ml.member_id}_Vy"] = vy_edit
                self.active_widgets[f"load_{ml.member_id}_Vz"] = vz_edit

    def save_current_properties(self) -> None:
        """Saves current fields from the inspector back to the active project object."""
        if not self.state.project or not self.current_editing_type:
            return
            
        project = self.state.project
        item_type = self.current_editing_type
        item_id = self.current_editing_id
        
        try:
            if item_type == "settings":
                if "mesh_size" in self.active_widgets:
                    self.state.mesh_size = float(self.active_widgets["mesh_size"].text())
                if "max_steps" in self.active_widgets:
                    self.state.max_steps = int(self.active_widgets["max_steps"].text())
                if "max_iterations" in self.active_widgets:
                    self.state.max_iterations = int(self.active_widgets["max_iterations"].text())
                if "conv_tol" in self.active_widgets:
                    self.state.conv_tol = float(self.active_widgets["conv_tol"].text())
                if "hardening_h" in self.active_widgets:
                    self.state.hardening_h = float(self.active_widgets["hardening_h"].text())
                self.log(f"[Settings] Updated Analysis Settings: mesh={self.state.mesh_size}mm, steps={self.state.max_steps}, H={self.state.hardening_h}MPa.")

            elif item_type == "plate":
                plate = next(p for p in project.plates if p.id == item_id)
                if "thickness" in self.active_widgets:
                    plate.thickness = float(self.active_widgets["thickness"].text())
                if "material_id" in self.active_widgets:
                    plate.material_id = self.active_widgets["material_id"].currentText()
                self.log(f"[Sync] Updated Plate {plate.id}: Thickness = {plate.thickness} mm, Material = {plate.material_id}")
                
            elif item_type == "bolt":
                bolt = next(b for b in project.bolts if b.id == item_id)
                if "diameter" in self.active_widgets:
                    bolt.diameter = float(self.active_widgets["diameter"].currentText())
                if "grade_id" in self.active_widgets:
                    bolt.grade_id = self.active_widgets["grade_id"].currentText()
                if "hole_type" in self.active_widgets:
                    bolt.hole_type = self.active_widgets["hole_type"].currentText()
                if "pos_x" in self.active_widgets and "pos_y" in self.active_widgets and "pos_z" in self.active_widgets:
                    bolt.position.x = float(self.active_widgets["pos_x"].text())
                    bolt.position.y = float(self.active_widgets["pos_y"].text())
                    bolt.position.z = float(self.active_widgets["pos_z"].text())
                self.log(f"[Sync] Updated Bolt {bolt.id}: Dia = {bolt.diameter} mm, Pos = ({bolt.position.x}, {bolt.position.y}, {bolt.position.z}) mm")
                
            elif item_type == "weld":
                weld = next(w for w in project.welds if w.id == item_id)
                if "throat_thickness" in self.active_widgets:
                    weld.throat_thickness = float(self.active_widgets["throat_thickness"].text())
                self.log(f"[Sync] Updated Weld {weld.id}: Throat = {weld.throat_thickness} mm")
                
            elif item_type == "material":
                mat = next(m for m in project.materials if m.id == item_id)
                if "fy" in self.active_widgets:
                    mat.fy = float(self.active_widgets["fy"].text())
                if "fu" in self.active_widgets:
                    mat.fu = float(self.active_widgets["fu"].text())
                if "E" in self.active_widgets:
                    mat.E = float(self.active_widgets["E"].text())
                self.log(f"[Sync] Updated Material {mat.id}: fy = {mat.fy} MPa, fu = {mat.fu} MPa, E = {mat.E} MPa")
                
            elif item_type == "load_case":
                lc = next(l for l in project.load_cases if l.id == item_id)
                for ml in lc.member_loads:
                    kn = f"load_{ml.member_id}_N"
                    kvy = f"load_{ml.member_id}_Vy"
                    kvz = f"load_{ml.member_id}_Vz"
                    if kn in self.active_widgets:
                        ml.N = float(self.active_widgets[kn].text())
                    if kvy in self.active_widgets:
                        ml.Vy = float(self.active_widgets[kvy].text())
                    if kvz in self.active_widgets:
                        ml.Vz = float(self.active_widgets[kvz].text())
                self.log(f"[Sync] Updated Load Case {lc.id} member forces.")
                
            self.rebuild_model_and_viewport()
            
        except Exception as e:
            self.log(f"[Sync Error] Failed to apply property updates: {str(e)}")

    def clear_property_form(self) -> None:
        while self.prop_form.rowCount() > 0:
            self.prop_form.removeRow(0)

    def rebuild_model_and_viewport(self) -> None:
        """Rebuilds the CBFEM mesh model from the project, clears stale solver results, and refreshes the tree and viewport."""
        if not self.state.project:
            return
        
        # Clear results
        self.state.displacements = None
        self.state.reactions = None
        self.state.stresses = None
        self.state.summary = None
        
        try:
            model = CBFEMBuilder.build_analysis_model(
                self.state.project,
                mesh_size=self.state.mesh_size,
                hardening_h=self.state.hardening_h
            )
            self.state.model = model
            self.log("[Mesh Builder] Dynamic mesh generated. Solver results cleared.")
        except Exception as e:
            self.state.model = None
            self.log(f"[Mesh Builder Error] Could not construct mesh: {str(e)}")
            
        self.populate_project_tree()
        self.update_viewport()
        self.update_dashboard()

    # -------------------------------------------------------------
    # ACTIONS & ANALYSIS
    # -------------------------------------------------------------
    def on_open_project(self) -> None:
        filepath, _ = QFileDialog.getOpenFileName(self, "Open Connection Project", "", "Project Files (*.json)")
        if filepath:
            try:
                project, warnings = ProjectIO.load_project(filepath)
                self.state.set_project(project, filepath)
                self.rebuild_model_and_viewport()
                self.log(f"Loaded project: {project.name} from {filepath}")
                for w in warnings:
                    self.log(f"WARNING: {w}")
            except Exception as e:
                QMessageBox.critical(self, "Project IO Error", f"Failed to load project database:\n{str(e)}")

    def on_save_project(self) -> None:
        if not self.state.project:
            return
        
        filepath = self.state.filepath
        if not filepath:
            filepath, _ = QFileDialog.getSaveFileName(self, "Save Connection Project", "", "Project Files (*.json)")
            
        if filepath:
            try:
                ProjectIO.save_project(self.state.project, filepath)
                self.state.filepath = filepath
                self.log(f"Saved connection project file successfully to {filepath}")
            except Exception as e:
                QMessageBox.critical(self, "Project IO Error", f"Failed to save project database:\n{str(e)}")

    def on_validate_model(self) -> None:
        project = self.state.project
        if not project:
            return

        self.log("\n--- Running Pre-Analysis Model Checks ---")
        try:
            model = CBFEMBuilder.build_analysis_model(project, mesh_size=self.state.mesh_size, hardening_h=self.state.hardening_h)
            is_valid, msgs = ConnectionDiagnostics.run_preanalysis_checks(model)
            
            for m in msgs:
                self.log(m)

            if is_valid:
                self.log("Validation Successful: Model topology is healthy and ready to solve.")
                QMessageBox.information(self, "Validation", "Model validation completed successfully. Ready to analyze.")
            else:
                self.log("Validation Failed: Please resolve warnings/errors in topology.")
                QMessageBox.warning(self, "Validation Warning", "Model validation failed. See diagnostics log.")
        except Exception as e:
            self.log(f"Validation Error: {str(e)}")
            QMessageBox.critical(self, "Validation Error", f"Model validation encountered critical exception:\n{str(e)}")

    def on_run_analysis(self) -> None:
        project = self.state.project
        if not project:
            return

        self.log("\n--- Starting Structural CBFEM Analysis ---")
        try:
            # Step 1: Model build
            self.log("Generating finite element mesh and spring connectors...")
            model = CBFEMBuilder.build_analysis_model(project, mesh_size=self.state.mesh_size, hardening_h=self.state.hardening_h)
            self.log(f"Mesh Nodes: {len(model.nodes)}, Shell Elements: {len(model.elements)}, Spring Links: {len(model.springs)}")

            # Step 2: Pre-check connectivity
            is_valid, msgs = ConnectionDiagnostics.run_preanalysis_checks(model)
            for m in msgs:
                self.log(m)

            # Step 3: Solve nonlinear system using Newton-Raphson load-stepping
            self.log("Solving nonlinear system using Newton-Raphson load-stepping (contact + bolt yielding)...")
            from steeljoint.fem.solver_nonlinear import NonlinearStaticSolver, NonlinearAnalysisSettings
            from steeljoint.domain.result import SolverDiagnostics, AnalysisStatus
            
            settings = NonlinearAnalysisSettings(
                max_steps=int(self.state.max_steps),
                max_iterations=int(self.state.max_iterations)
            )
            res_nl = NonlinearStaticSolver.solve_nonlinear(model, settings)
            
            # Print convergence history to console
            self.log("Convergence History:")
            for entry in res_nl.convergence_history:
                self.log(f"  Step {entry['step']} ({entry['factor']*100.0:.0f}%), Iter {entry['iteration']}: Residual = {entry['force_residual']:.4e}, Disp = {entry['displacement_increment']:.4e}")
            
            if not res_nl.converged:
                self.log(f"SOLVER CRITICAL ERROR: {res_nl.message}")
                QMessageBox.critical(self, "Solver Error", f"Nonlinear analysis failed to converge: {res_nl.message}")
                return
                
            U = res_nl.U
            R = res_nl.R
            diag = SolverDiagnostics(
                status=res_nl.status,
                message=res_nl.message,
                residual_norm=0.0,
                max_displacement=float(np.max(np.abs(U))) if len(U) > 0 else 0.0,
                warnings=[],
                convergence_history=res_nl.convergence_history
            )
            
            self.log(f"Solver Status: {diag.message}")
            self.log(f"Maximum displacement: {diag.max_displacement:.4f} mm")

            # Step 5: Element stress recovery
            self.log("Recovering plane stress values and von Mises stress contours...")
            stresses = FEMPostProcessor.compute_element_stresses(model, model.elements, U)

            # Step 6: Code Standard Checks
            self.log(f"Performing design standard checks ({project.design_code})...")
            check_results = CBFEMCheckRunner.run_checks(project, model, U, stresses)

            # Step 7: Governing Design Summary
            summary = DesignSummaryAggregator.aggregate(check_results, diag)
            self.log(f"Governing Design Check Ratio: {summary.governing_utilization * 100.0:.1f}%")
            self.log(f"Controlling Check: {summary.governing_check}")
            self.log(f"Global Status: {summary.overall_status}")

            # Store solved state
            self.state.model = model
            self.state.displacements = U
            self.state.reactions = R
            self.state.stresses = stresses
            self.state.summary = summary

            # Update Viewport and dashboard
            self.update_viewport()
            self.update_dashboard()

            # Update utilization tables
            self.populate_utilization_tables(check_results, summary)

            QMessageBox.information(self, "Solve Complete", f"Analysis completed successfully.\nGoverning Ratio: {summary.governing_utilization * 100.0:.1f}%\nStatus: {summary.overall_status}")

        except Exception as e:
            self.log(f"Solver Error: {str(e)}")
            QMessageBox.critical(self, "Solver Failure", f"Structural solver failed with error:\n{str(e)}")

    def update_viewport(self) -> None:
        """Triggers canvas redraw based on current viewport control selections."""
        project = self.state.project
        model = self.state.model
        if not project or not model:
            return
            
        U = self.state.displacements
        stresses = self.state.stresses
        summary = self.state.summary
        reactions = self.state.reactions
        
        # Read contour selection
        contour_map = {
            "Von Mises Stress": "stress",
            "Equivalent Plastic Strain (PEEQ)": "plastic_strain",
            "None": "none"
        }
        contour_type = contour_map.get(self.combo_contour.currentText(), "stress")
        
        # Read scale factor
        scale_map = {
            "Undeformed": 0.0,
            "1x (True)": 1.0,
            "5x": 5.0,
            "10x": 10.0,
            "50x": 50.0,
            "100x": 100.0
        }
        scale_factor = scale_map.get(self.combo_scale.currentText(), 10.0)
        
        # Read toggles
        show_mesh = self.chk_mesh.isChecked()
        show_boundaries = self.chk_boundaries.isChecked()
        show_reactions = self.chk_reactions.isChecked()

        # Read plate alpha from slider (int 15–100 → float 0.15–1.00)
        plate_alpha = self.slider_alpha.value() / 100.0
        self.lbl_alpha.setText(f"{plate_alpha:.2f}")

        # Build bolt utilization map
        bolt_utilization = {}
        if summary and summary.component_results:
            for res in summary.component_results:
                if "Bolt" in res.check_name:
                    current = bolt_utilization.get(res.object_id, 0.0)
                    bolt_utilization[res.object_id] = max(current, res.utilization)

        self.canvas.plot_model(
            model=model,
            stresses=stresses,
            U=U,
            scale_factor=scale_factor,
            contour_type=contour_type,
            show_mesh=show_mesh,
            bolt_utilization=bolt_utilization,
            overall_status=summary.overall_status if summary else None,
            governing_util=summary.governing_utilization if summary else None,
            model_code=project.design_code,
            show_boundaries=show_boundaries,
            show_reactions=show_reactions,
            reactions=reactions,
            plate_alpha=plate_alpha
        )

    def update_dashboard(self) -> None:
        """Updates the status cards on the dashboard at the top of the center panel."""
        summary = self.state.summary
        if not summary:
            # Set to Unsolved State
            self.lbl_co_val.setText("NOT RUN")
            self.lbl_co_val.setStyleSheet("color: #718096;")
            self.lbl_cp_val.setText("-")
            self.lbl_cp_val.setStyleSheet("color: #718096;")
            self.lbl_cb_val.setText("-")
            self.lbl_cb_val.setStyleSheet("color: #718096;")
            self.lbl_cw_val.setText("-")
            self.lbl_cw_val.setStyleSheet("color: #718096;")
            return

        # Overall Status
        status = summary.overall_status
        self.lbl_co_val.setText(str(status))
        if status == "PASS":
            self.lbl_co_val.setStyleSheet("color: #2ecc71; font-weight: bold;")
        elif status == "FAIL":
            self.lbl_co_val.setStyleSheet("color: #e74c3c; font-weight: bold;")
        else:
            self.lbl_co_val.setStyleSheet("color: #f1c40f; font-weight: bold;")

        # Find component max utilities
        max_plate = 0.0
        max_bolt = 0.0
        max_weld = 0.0
        for res in summary.component_results:
            if "Plate" in res.check_name or "Strain" in res.check_name:
                max_plate = max(max_plate, res.utilization)
            elif "Bolt" in res.check_name or "Bearing" in res.check_name:
                max_bolt = max(max_bolt, res.utilization)
            elif "Weld" in res.check_name:
                max_weld = max(max_weld, res.utilization)

        # Update labels
        self.lbl_cp_val.setText(f"{max_plate * 5.0:.2f}% / 5.0%") # Limit strain is 5% in Eurocode
        if max_plate < 0.95:
            self.lbl_cp_val.setStyleSheet("color: #2ecc71;")
        elif max_plate <= 1.0:
            self.lbl_cp_val.setStyleSheet("color: #e67e22;")
        else:
            self.lbl_cp_val.setStyleSheet("color: #e74c3c;")

        # Bolts
        self.lbl_cb_val.setText(f"{max_bolt * 100.0:.1f}%")
        if max_bolt < 0.95:
            self.lbl_cb_val.setStyleSheet("color: #2ecc71;")
        elif max_bolt <= 1.0:
            self.lbl_cb_val.setStyleSheet("color: #e67e22;")
        else:
            self.lbl_cb_val.setStyleSheet("color: #e74c3c;")

        # Welds
        self.lbl_cw_val.setText(f"{max_weld * 100.0:.1f}%")
        if max_weld < 0.95:
            self.lbl_cw_val.setStyleSheet("color: #2ecc71;")
        elif max_weld <= 1.0:
            self.lbl_cw_val.setStyleSheet("color: #e67e22;")
        else:
            self.lbl_cw_val.setStyleSheet("color: #e74c3c;")

    def populate_utilization_tables(self, results: list, summary: any) -> None:
        """Populates overall checks and component-specific detailed tables."""
        # 1. Overall Summary Table
        self.results_table.setRowCount(0)
        self.results_table.setRowCount(len(results))
        for row, res in enumerate(results):
            self.results_table.setItem(row, 0, QTableWidgetItem(res.object_id))
            self.results_table.setItem(row, 1, QTableWidgetItem(res.check_name))
            self.results_table.setItem(row, 2, QTableWidgetItem(f"{res.demand:.2f}"))
            self.results_table.setItem(row, 3, QTableWidgetItem(f"{res.capacity:.2f}"))
            
            ratio_item = QTableWidgetItem(f"{res.utilization * 100.0:.1f}%")
            if res.status == "PASS":
                ratio_item.setBackground(QColor(46, 204, 113, 100))
            elif res.status == "FAIL":
                ratio_item.setBackground(QColor(231, 76, 60, 100))
            else:
                ratio_item.setBackground(QColor(241, 196, 15, 100))
            self.results_table.setItem(row, 4, ratio_item)

        # -------------------------------------------------------------
        # 2. Plates Detailed Check Table
        # -------------------------------------------------------------
        self.plates_table.setRowCount(0)
        plates_list = self.state.project.plates
        self.plates_table.setRowCount(len(plates_list))
        
        for idx, plate in enumerate(plates_list):
            y_check = next((r for r in results if r.object_id == plate.id and "Yield" in r.check_name), None)
            s_check = next((r for r in results if r.object_id == plate.id and "Strain" in r.check_name), None)
            
            max_stress = y_check.demand if y_check else 0.0
            max_peeq = s_check.demand if s_check else 0.0
            ratio = max(y_check.utilization if y_check else 0.0, s_check.utilization if s_check else 0.0)
            status = "PASS" if (not y_check or y_check.status == "PASS") and (not s_check or s_check.status == "PASS") else "FAIL"
            
            self.plates_table.setItem(idx, 0, QTableWidgetItem(plate.id))
            self.plates_table.setItem(idx, 1, QTableWidgetItem(plate.material_id))
            self.plates_table.setItem(idx, 2, QTableWidgetItem(f"{plate.thickness}"))
            self.plates_table.setItem(idx, 3, QTableWidgetItem(f"{max_stress:.1f}"))
            self.plates_table.setItem(idx, 4, QTableWidgetItem(f"{max_peeq * 100.0:.3f}%"))
            
            status_item = QTableWidgetItem(status)
            if status == "PASS":
                status_item.setBackground(QColor(46, 204, 113, 100))
            else:
                status_item.setBackground(QColor(231, 76, 60, 100))
            self.plates_table.setItem(idx, 5, status_item)
            self.plates_table.setItem(idx, 6, QTableWidgetItem(f"{ratio * 100.0:.1f}%"))
            self.plates_table.setItem(idx, 7, QTableWidgetItem(y_check.clause_ref if y_check else "-"))
            self.plates_table.setItem(idx, 8, QTableWidgetItem(y_check.formula_ref if y_check else "-"))

        # -------------------------------------------------------------
        # 3. Bolts Detailed Check Table
        # -------------------------------------------------------------
        self.bolts_table.setRowCount(0)
        bolts_list = self.state.project.bolts
        self.bolts_table.setRowCount(len(bolts_list))
        
        for idx, bolt in enumerate(bolts_list):
            ten_check = next((r for r in results if r.object_id == bolt.id and "Tension" in r.check_name), None)
            shr_check = next((r for r in results if r.object_id == bolt.id and "Shear" in r.check_name), None)
            comb_check = next((r for r in results if r.object_id == bolt.id and "Combined" in r.check_name), None)
            bearing_checks = [r for r in results if r.object_id == bolt.id and "Bearing" in r.check_name]
            
            tension_f = ten_check.demand if ten_check else 0.0
            tension_c = ten_check.capacity if ten_check else 0.0
            shear_f = shr_check.demand if shr_check else 0.0
            shear_c = shr_check.capacity if shr_check else 0.0
            
            max_bear_ratio = max([r.utilization for r in bearing_checks]) if bearing_checks else 0.0
            gov_ratio = max(
                ten_check.utilization if ten_check else 0.0,
                shr_check.utilization if shr_check else 0.0,
                comb_check.utilization if comb_check else 0.0,
                max_bear_ratio
            )
            status = "PASS" if gov_ratio <= 1.0 else "FAIL"
            
            self.bolts_table.setItem(idx, 0, QTableWidgetItem(bolt.id))
            self.bolts_table.setItem(idx, 1, QTableWidgetItem(bolt.grade_id))
            self.bolts_table.setItem(idx, 2, QTableWidgetItem(f"{bolt.diameter}"))
            self.bolts_table.setItem(idx, 3, QTableWidgetItem(f"{tension_f:.1f}"))
            self.bolts_table.setItem(idx, 4, QTableWidgetItem(f"{tension_c:.1f}"))
            self.bolts_table.setItem(idx, 5, QTableWidgetItem(f"{shear_f:.1f}"))
            self.bolts_table.setItem(idx, 6, QTableWidgetItem(f"{shear_c:.1f}"))
            self.bolts_table.setItem(idx, 7, QTableWidgetItem(f"{max_bear_ratio * 100.0:.1f}%"))
            self.bolts_table.setItem(idx, 8, QTableWidgetItem(f"{gov_ratio * 100.0:.1f}%"))
            
            status_item = QTableWidgetItem(status)
            if status == "PASS":
                status_item.setBackground(QColor(46, 204, 113, 100))
            else:
                status_item.setBackground(QColor(231, 76, 60, 100))
            self.bolts_table.setItem(idx, 9, status_item)
            self.bolts_table.setItem(idx, 10, QTableWidgetItem(comb_check.clause_ref if comb_check else "-"))
            self.bolts_table.setItem(idx, 11, QTableWidgetItem(comb_check.formula_ref if comb_check else "-"))

        # -------------------------------------------------------------
        # 4. Welds Detailed Check Table
        # -------------------------------------------------------------
        self.welds_table.setRowCount(0)
        welds_list = self.state.project.welds
        self.welds_table.setRowCount(len(welds_list))
        
        for idx, weld in enumerate(welds_list):
            w_check = next((r for r in results if r.object_id == weld.id and "Weld" in r.check_name), None)
            
            max_stress = w_check.demand if w_check else 0.0
            capacity = w_check.capacity if w_check else 0.0
            ratio = w_check.utilization if w_check else 0.0
            status = w_check.status if w_check else "PASS"
            
            self.welds_table.setItem(idx, 0, QTableWidgetItem(weld.id))
            self.welds_table.setItem(idx, 1, QTableWidgetItem(", ".join(weld.connected_plates)))
            self.welds_table.setItem(idx, 2, QTableWidgetItem(f"{weld.throat_thickness}"))
            self.welds_table.setItem(idx, 3, QTableWidgetItem(f"{max_stress:.1f}"))
            self.welds_table.setItem(idx, 4, QTableWidgetItem(f"{capacity:.1f}"))
            
            status_item = QTableWidgetItem(str(status))
            if status == "PASS":
                status_item.setBackground(QColor(46, 204, 113, 100))
            else:
                status_item.setBackground(QColor(231, 76, 60, 100))
            self.welds_table.setItem(idx, 5, status_item)
            self.welds_table.setItem(idx, 6, QTableWidgetItem(f"{ratio * 100.0:.1f}%"))
            self.welds_table.setItem(idx, 7, QTableWidgetItem(w_check.clause_ref if w_check else "-"))
            self.welds_table.setItem(idx, 8, QTableWidgetItem(w_check.formula_ref if w_check else "-"))

    def on_export_report(self) -> None:
        if not self.state.project or not self.state.summary:
            QMessageBox.warning(self, "Export Report", "No analysis results available to export. Run analysis first.")
            return

        filepath, _ = QFileDialog.getSaveFileName(self, "Export Verification PDF", "calculation_report.pdf", "PDF Files (*.pdf);;HTML Files (*.html)")
        if filepath:
            try:
                res_path = ReportCompiler.generate_report(self.state.project, self.state.summary, filepath)
                self.log(f"Exported calculation report successfully to {res_path}")
                QMessageBox.information(self, "Report Exported", f"Verification report written successfully:\n{res_path}")
            except Exception as e:
                QMessageBox.critical(self, "Report Export Error", f"Failed to generate calculation sheet:\n{str(e)}")
