import json
import datetime
from typing import Dict, Any, Tuple, List
from pydantic import ValidationError
from steeljoint.domain.exceptions import ProjectIOError
from steeljoint.domain.project import ConnectionProject

class ProjectIO:
    """Manages serialization, deserialization, and migration of steel connection project files."""

    SCHEMA_VERSION = "1.0.0"
    SOFTWARE_VERSION = "0.1.0"

    @staticmethod
    def save_project(project: ConnectionProject, filepath: str) -> None:
        """Serializes a ConnectionProject to a versioned JSON file."""
        try:
            # Dump Pydantic model to dict
            data = json.loads(project.model_dump_json())
            
            # Wrap in versioned schema envelope
            envelope = {
                "schema_version": ProjectIO.SCHEMA_VERSION,
                "software_version": ProjectIO.SOFTWARE_VERSION,
                "created_at": datetime.datetime.now().isoformat(),
                "project_data": data
            }

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(envelope, f, indent=4)
        except Exception as e:
            raise ProjectIOError(f"Failed to write project file to {filepath}: {str(e)}")

    @staticmethod
    def load_project(filepath: str) -> Tuple[ConnectionProject, List[str]]:
        """
        Deserializes a ConnectionProject from JSON.
        Returns:
            project: ConnectionProject instance
            warnings: List of schema migration or compatibility warnings.
        """
        warnings = []
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                envelope = json.load(f)
        except Exception as e:
            raise ProjectIOError(f"Failed to read project file from {filepath}: {str(e)}")

        if not isinstance(envelope, dict):
            raise ProjectIOError("Invalid project file: expected a JSON object envelope.")

        # Check version schema
        schema_ver = envelope.get("schema_version")
        if not schema_ver:
            warnings.append("Project file does not contain a schema version. Assuming legacy version.")
        elif schema_ver != ProjectIO.SCHEMA_VERSION:
            warnings.append(f"Schema version mismatch: file has version '{schema_ver}', software supports '{ProjectIO.SCHEMA_VERSION}'. Attempting migration.")

        project_data = envelope.get("project_data")
        if not project_data:
            # Fallback if the file is just raw project data without envelope
            project_data = envelope
            warnings.append("Project file is not wrapped in a schema envelope; reading raw project data.")

        try:
            project = ConnectionProject.model_validate(project_data)
            return project, warnings
        except ValidationError as ve:
            raise ProjectIOError(f"Validation failed while parsing project database: {str(ve)}")
