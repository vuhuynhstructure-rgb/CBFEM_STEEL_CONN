import os
import pytest
from pydantic import ValidationError
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.materials import MaterialSteel
from steeljoint.io.project_io import ProjectIO
from steeljoint.domain.exceptions import ProjectIOError

def test_project_save_and_load():
    project = ConnectionProject(id="P1", name="Moment Connection Test")
    project.materials.append(MaterialSteel(id="S235", name="Steel S235", fy=235.0, fu=360.0))

    filepath = "temp_moment_test.json"
    try:
        # Save
        ProjectIO.save_project(project, filepath)
        assert os.path.exists(filepath)

        # Load
        loaded_proj, warnings = ProjectIO.load_project(filepath)
        assert loaded_proj.id == "P1"
        assert loaded_proj.name == "Moment Connection Test"
        assert len(loaded_proj.materials) == 1
        assert loaded_proj.materials[0].id == "S235"
        assert len(warnings) == 0
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

def test_invalid_project_load():
    # Write corrupt JSON
    filepath = "temp_corrupt.json"
    with open(filepath, "w") as f:
        f.write("{invalid_json: true}")

    try:
        with pytest.raises(ProjectIOError):
            ProjectIO.load_project(filepath)
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)
