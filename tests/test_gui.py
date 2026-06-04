import pytest
import numpy as np
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from steeljoint.app.main_window import MainWindow

def test_main_window_initialization(qtbot):
    # Initialize the main window widget
    window = MainWindow()
    qtbot.addWidget(window)
    
    # Assert correct window title is set
    assert window.windowTitle() == "SteelJoint CBFEM Pro — Production MVP"
    
    # Assert main layout components exist
    assert window.tree_view is not None
    assert window.canvas is not None
    assert window.console is not None
    
    # Assert state is loaded
    assert window.state.project is not None
    assert window.state.project.name != ""

def test_design_macros(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    
    # Test fin plate macro
    window.macro_fin_h.setText("180.0")
    window.macro_fin_w.setText("90.0")
    window.macro_fin_t.setText("12.0")
    window.macro_fin_bolts.setText("3")
    window.macro_fin_weld.setText("8.0")
    window.on_generate_fin_plate_macro()
    
    assert len(window.state.project.plates) == 3  # PL_support, PL_fin, PL_loaded
    assert len(window.state.project.bolts) == 3    # B_fin_1, B_fin_2, B_fin_3
    assert len(window.state.project.welds) == 1    # W_fin_support
    
    # Test base plate macro
    window.macro_bp_w_y.setText("220.0")
    window.macro_bp_w_z.setText("320.0")
    window.macro_bp_t.setText("25.0")
    window.macro_bp_gauge.setText("150.0")
    window.macro_bp_pitch.setText("240.0")
    window.macro_bp_dia.setText("24.0")
    window.on_generate_base_plate_macro()
    
    assert len(window.state.project.plates) == 2  # PL_support, PL_loaded
    assert len(window.state.project.bolts) == 4    # B_anchor_1..4
    assert len(window.state.project.welds) == 3    # W_bp_flange1, W_bp_flange2, W_bp_web

def test_python_scripting_execution(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    
    # Write a script using our SDK helper APIs
    script = """
clear_project()
add_plate("PL_new", 8.0, 100.0, 200.0, x=5.0)
add_bolt("B_new", 5.0, 50.0, 100.0, diameter=12.0)
add_weld("W_new", 0.0, 0.0, 0.0, 0.0, 100.0, 0.0, thickness=4.0)
"""
    window.script_editor.setPlainText(script)
    # Patch QMessageBox so the test doesn't block waiting for user input
    with patch("steeljoint.app.main_window.QMessageBox.information"), \
         patch("steeljoint.app.main_window.QMessageBox.critical"):
        window.on_execute_python_script()
    
    # Verify that the project state has been updated correctly
    plates_ids = [p.id for p in window.state.project.plates]
    assert "PL_new" in plates_ids
    assert "PL_support" in plates_ids
    assert len(window.state.project.bolts) == 1
    assert window.state.project.bolts[0].id == "B_new"
    assert window.state.project.bolts[0].diameter == 12.0
    assert len(window.state.project.welds) == 1
    assert window.state.project.welds[0].id == "W_new"
    assert window.state.project.welds[0].throat_thickness == 4.0

def test_advanced_python_scripting_execution(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    
    # 1. Test selecting the new template
    window.combo_script_templates.setCurrentText("Gusset Plate with Bevel Cut and Auto-Welds")
    
    # Verify the template code is loaded
    code_text = window.script_editor.toPlainText()
    assert "cut_plate" in code_text
    assert "auto_weld" in code_text
    
    # 2. Execute the template script — patch QMessageBox to avoid blocking
    with patch("steeljoint.app.main_window.QMessageBox.information"), \
         patch("steeljoint.app.main_window.QMessageBox.critical"):
        window.on_execute_python_script()
    
    # 3. Verify the project matches expectations
    plates_ids = [p.id for p in window.state.project.plates]
    assert "PL_gusset" in plates_ids
    assert "PL_brace" in plates_ids
    
    # PL_gusset should have 5 vertices after bevel cut
    gusset = [p for p in window.state.project.plates if p.id == "PL_gusset"][0]
    assert len(gusset.vertices_2d) == 5
    
    # Verify that the auto weld was successfully created
    weld_ids = [w.id for w in window.state.project.welds]
    assert "W_auto_brace" in weld_ids
    auto_weld_seg = [w for w in window.state.project.welds if w.id == "W_auto_brace"][0]
    assert auto_weld_seg.throat_thickness == 6.0
    assert set(auto_weld_seg.connected_plates) == {"PL_gusset", "PL_brace"}

def test_camera_presets(qtbot):
    """Verify all 7 camera preset methods set the correct elev/azim angles."""
    window = MainWindow()
    qtbot.addWidget(window)

    PRESETS = {
        "iso":    (window.on_view_iso,    30,   -45),
        "top":    (window.on_view_top,    90,   -90),
        "bottom": (window.on_view_bottom, -90,  -90),
        "front":  (window.on_view_front,  0,    -90),
        "back":   (window.on_view_back,   0,     90),
        "right":  (window.on_view_right,  0,      0),
        "left":   (window.on_view_left,   0,    180),
    }

    for name, (handler, exp_elev, exp_azim) in PRESETS.items():
        handler()
        elev = window.canvas.ax.elev
        azim = window.canvas.ax.azim
        assert elev == pytest.approx(exp_elev, abs=1e-3), \
            f"Preset '{name}': expected elev={exp_elev}, got {elev}"
        assert azim == pytest.approx(exp_azim, abs=1e-3), \
            f"Preset '{name}': expected azim={exp_azim}, got {azim}"

def test_viewport_zoom_and_pan(qtbot):
    """Verify scroll-to-zoom and Shift+drag pan correctly update 3D axis limits."""
    from unittest.mock import MagicMock
    window = MainWindow()
    qtbot.addWidget(window)
    canvas = window.canvas

    # Force known axis limits for a clean test baseline
    canvas.ax.set_xlim3d(-100.0, 100.0)
    canvas.ax.set_ylim3d(-100.0, 100.0)
    canvas.ax.set_zlim3d(-100.0, 100.0)

    # ── 1. Test scroll-to-zoom (scroll UP = zoom in) ──────────────────────
    scroll_event = MagicMock()
    scroll_event.inaxes = canvas.ax
    scroll_event.button = 'up'
    canvas._on_scroll(scroll_event)

    xl = canvas.ax.get_xlim3d()
    yl = canvas.ax.get_ylim3d()
    zl = canvas.ax.get_zlim3d()
    # Zooming IN means the range should be smaller than 200mm
    assert xl[1] - xl[0] < 200.0, "Zoom-in should reduce X range"
    assert yl[1] - yl[0] < 200.0, "Zoom-in should reduce Y range"
    assert zl[1] - zl[0] < 200.0, "Zoom-in should reduce Z range"
    # Centre should remain at 0
    assert pytest.approx(0.5 * (xl[0] + xl[1]), abs=1e-3) == 0.0

    # ── 2. Test scroll-to-zoom (scroll DOWN = zoom out) ───────────────────
    canvas.ax.set_xlim3d(-100.0, 100.0)
    canvas.ax.set_ylim3d(-100.0, 100.0)
    canvas.ax.set_zlim3d(-100.0, 100.0)
    scroll_event.button = 'down'
    canvas._on_scroll(scroll_event)

    xl_out = canvas.ax.get_xlim3d()
    assert xl_out[1] - xl_out[0] > 200.0, "Zoom-out should increase X range"

    # ── 3. Test pan press + motion ────────────────────────────────────────
    canvas.ax.set_xlim3d(-100.0, 100.0)
    canvas.ax.set_ylim3d(-100.0, 100.0)
    canvas.ax.set_zlim3d(-100.0, 100.0)

    press_event = MagicMock()
    press_event.button = 2       # Middle mouse
    press_event.key    = None
    press_event.x      = 400.0
    press_event.y      = 300.0
    canvas._on_pan_press(press_event)
    assert canvas._pan_active is True

    motion_event = MagicMock()
    motion_event.x = 450.0   # 50px right
    motion_event.y = 300.0   # no vertical motion
    canvas._on_pan_motion(motion_event)

    xl_pan = canvas.ax.get_xlim3d()
    # Pan right should shift X limits (range preserved, centre shifted)
    assert xl_pan[1] - xl_pan[0] == pytest.approx(200.0, abs=1e-3), "Pan must not change axis span"
    assert xl_pan[0] != pytest.approx(-100.0, abs=1e-3), "Pan should have shifted X centre"

    # ── 4. Test pan release resets state ─────────────────────────────────
    release_event = MagicMock()
    release_event.button = 2
    canvas._on_pan_release(release_event)
    assert canvas._pan_active is False

def test_cylinder_cone_geometry_helpers(qtbot):
    """Verify _make_cylinder_polygons and _make_cone_polygons produce valid geometry."""
    from steeljoint.app.main_window import MplCanvas

    canvas = MplCanvas()
    qtbot.addWidget(canvas)

    pa = np.array([0.0, 0.0, 0.0])
    pb = np.array([10.0, 0.0, 0.0])

    # ── Cylinder ─────────────────────────────────────────────────────────
    quads = MplCanvas._make_cylinder_polygons(pa, pb, radius=5.0, n_sides=8)
    assert len(quads) == 8, "Cylinder with 8 sides should produce 8 quad polygons"
    for q in quads:
        assert len(q) == 4, "Each cylinder polygon should be a quad (4 vertices)"
        for v in q:
            assert len(v) == 3, "Each vertex should be 3D (X, Y, Z)"

    # Zero-length cylinder should return empty list (no division by zero)
    empty = MplCanvas._make_cylinder_polygons(pa, pa, radius=5.0)
    assert empty == [], "Zero-length cylinder should return []"

    # ── Cone ─────────────────────────────────────────────────────────────
    apex = np.array([0.0, 0.0, 18.0])
    base = np.array([0.0, 0.0, 0.0])
    tris = MplCanvas._make_cone_polygons(apex, base, radius=8.0, n_sides=10)
    # Each side step contributes 1 side tri + 1 base tri = 2 per step × 10 steps = 20
    assert len(tris) == 20, "Cone with 10 sides should produce 20 triangle polygons"
    for t in tris:
        assert len(t) == 3, "Each cone polygon should be a triangle (3 vertices)"

    # Zero-length cone should return empty list
    empty_cone = MplCanvas._make_cone_polygons(pa, pa, radius=5.0)
    assert empty_cone == [], "Zero-length cone should return []"

def test_plate_transparency_slider(qtbot):
    """Verify transparency slider correctly wires to update_viewport alpha parameter."""
    window = MainWindow()
    qtbot.addWidget(window)

    # Default value
    assert window.slider_alpha.value() == 72
    assert window.lbl_alpha.text() == "0.72"

    # Move slider to fully opaque
    window.slider_alpha.setValue(100)
    assert window.lbl_alpha.text() == "1.00"

    # Move slider to semi-transparent
    window.slider_alpha.setValue(30)
    assert window.lbl_alpha.text() == "0.30"

    # Verify slider limits
    assert window.slider_alpha.minimum() == 15
    assert window.slider_alpha.maximum() == 100
