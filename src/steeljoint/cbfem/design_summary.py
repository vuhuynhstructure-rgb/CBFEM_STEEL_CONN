import uuid
from typing import List
from steeljoint.domain.result import DesignSummary, ComponentCheckResult, CheckStatus, SolverDiagnostics

class DesignSummaryAggregator:
    """Aggregates individual component design check results into a single project summary."""

    @staticmethod
    def aggregate(
        results: List[ComponentCheckResult],
        solver_diag: SolverDiagnostics = None
    ) -> DesignSummary:
        """
        Gathers all component results and builds a project-level governing DesignSummary.
        """
        if not results:
            return DesignSummary(
                overall_status=CheckStatus.NOT_IMPLEMENTED,
                governing_utilization=0.0,
                governing_check="No checks executed",
                component_results=[]
            )

        # 1. Determine governing utilization and check
        gov_util = 0.0
        gov_check_name = "None"
        
        for res in results:
            if res.utilization > gov_util:
                gov_util = res.utilization
                gov_check_name = f"{res.check_name} for Component {res.object_id} ({res.utilization * 100.0:.1f}%)"

        # 2. Determine overall status
        # FAIL if any check is FAIL
        # WARNING if any check is WARNING or PRELIMINARY
        # NOT_IMPLEMENTED if any check is NOT_IMPLEMENTED and no FAIL/WARNING
        # PASS only if all checks are PASS
        overall = CheckStatus.PASS
        
        has_fail = any(res.status == CheckStatus.FAIL for res in results)
        has_warning = any(res.status == CheckStatus.WARNING for res in results)
        has_preliminary = any(res.status == CheckStatus.PRELIMINARY for res in results)
        has_not_implemented = any(res.status == CheckStatus.NOT_IMPLEMENTED for res in results)

        if has_fail:
            overall = CheckStatus.FAIL
        elif has_warning or has_preliminary or has_not_implemented:
            overall = CheckStatus.WARNING

        # Override if solver diagnostics indicates a failure
        if solver_diag and solver_diag.status != "Solved":
            overall = CheckStatus.FAIL

        # 3. Create unique provenance ID for audit traceability
        provenance = f"PROV-{uuid.uuid4().hex[:8].upper()}"

        return DesignSummary(
            overall_status=overall,
            governing_utilization=gov_util,
            governing_check=gov_check_name,
            component_results=results,
            solver_diagnostics=solver_diag,
            provenance_id=provenance
        )
