import os
from jinja2 import Environment, FileSystemLoader
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.result import DesignSummary
from steeljoint.reporting.report_model import ReportMetadata

class ReportCompiler:
    """Compiles connection analysis and code check results into HTML and PDF reports."""

    @staticmethod
    def render_html(
        project: ConnectionProject, 
        summary: DesignSummary, 
        meta: ReportMetadata = None
    ) -> str:
        """Renders the HTML report using Jinja2."""
        if meta is None:
            meta = ReportMetadata()

        # Locate the template directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        template_dir = os.path.join(current_dir, "templates")

        env = Environment(loader=FileSystemLoader(template_dir))
        template = env.get_template("report.html")

        # Prepare context variables
        context = {
            "meta": meta,
            "project": project,
            "summary": summary
        }

        return template.render(context)

    @staticmethod
    def generate_report(
        project: ConnectionProject,
        summary: DesignSummary,
        output_path: str,
        meta: ReportMetadata = None
    ) -> str:
        """
        Generates the calculation report.
        If output_path ends with .pdf, attempts WeasyPrint compilation.
        If WeasyPrint is missing or fails on Windows, saves as .html and warns.
        """
        html_content = ReportCompiler.render_html(project, summary, meta)

        # Decide output format based on extension
        base, ext = os.path.splitext(output_path)
        
        if ext.lower() == ".pdf":
            try:
                # Try WeasyPrint compilation
                from weasyprint import HTML
                HTML(string=html_content).write_pdf(output_path)
                return output_path
            except Exception as e:
                # Fallback to HTML
                html_path = base + ".html"
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(html_content)
                # Print warning or store in message
                print(f"WARNING: WeasyPrint PDF compilation failed ({str(e)}). Calculation report saved to HTML at: {html_path}")
                return html_path
        else:
            # Save directly as HTML
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html_content)
            return output_path
