import os
import pytest
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.result import DesignSummary, ComponentCheckResult, CheckStatus
from steeljoint.reporting.pdf_report import ReportCompiler

def test_html_report_rendering():
    project = ConnectionProject(id="PRJ1", name="Moment Splice Test", design_code="EN1993-1-8")
    
    comp_results = [
        ComponentCheckResult(
            object_id="B1",
            check_name="Bolt Tension",
            demand=15000.0,
            capacity=20000.0,
            utilization=0.75,
            unit="N",
            status=CheckStatus.PASS,
            clause_ref="Table 3.4",
            formula_ref="F_t_Rd",
            notes="Passed"
        )
    ]
    
    summary = DesignSummary(
        overall_status=CheckStatus.PASS,
        governing_utilization=0.75,
        governing_check="Bolt Tension for Component B1 (75.0%)",
        component_results=comp_results,
        provenance_id="PROV-TEST1"
    )

    # Render HTML content
    html_content = ReportCompiler.render_html(project, summary)
    
    assert "Moment Splice Test" in html_content
    assert "EN1993-1-8" in html_content
    assert "PROV-TEST1" in html_content
    assert "Safety Disclaimer" in html_content

    # Save to file locally
    out_file = "temp_report_test.html"
    try:
        res_path = ReportCompiler.generate_report(project, summary, out_file)
        assert os.path.exists(res_path)
    finally:
        if os.path.exists(out_file):
            os.remove(out_file)
