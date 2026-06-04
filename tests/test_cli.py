import os
import subprocess
import json
import sys
import tempfile
import shutil
import pytest

def test_cli_help():
    # Run the cli help command
    result = subprocess.run(
        [sys.executable, "-m", "steeljoint.cli.run_analysis", "--help"],
        capture_output=True,
        text=True
    )
    assert result.returncode == 0
    assert "SteelJoint CBFEM Pro" in result.stdout

def test_cli_analyze():
    # Set up temp directory
    with tempfile.TemporaryDirectory() as tmp_dir:
        input_file = os.path.join("examples", "fin_plate_shear_connection.json")
        assert os.path.exists(input_file)
        
        # Run analyze command
        result = subprocess.run(
            [sys.executable, "-m", "steeljoint.cli.run_analysis", "analyze", input_file, "--out", tmp_dir],
            capture_output=True,
            text=True
        )
        
        # Since the design checks pass, return code should be 0
        assert result.returncode == 0
        assert "RESULT: CONNECTION DESIGN PASSED" in result.stdout
        
        # Verify output files
        results_json = os.path.join(tmp_dir, "results.json")
        report_html = os.path.join(tmp_dir, "report.html")
        
        assert os.path.exists(results_json)
        assert os.path.exists(report_html)
        
        with open(results_json, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert "provenance_id" in data
            assert data["overall_status"] in ["PASS", "WARNING"]
            assert len(data["displacements"]) > 0
