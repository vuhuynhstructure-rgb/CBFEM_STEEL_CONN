from typing import List, Tuple
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.domain.result import SolverDiagnostics, AnalysisStatus

class ConnectionDiagnostics:
    """Performs structural health checking on the FE analysis model prior to solving."""

    @staticmethod
    def run_preanalysis_checks(model: AnalysisModel) -> Tuple[bool, List[str]]:
        """
        Runs connection topology validations.
        Checks:
        - Are there nodes?
        - Are there elements?
        - Are there boundary conditions (restraints)?
        - Are there loads?
        - Are there disconnected plate meshes (no springs connecting them)?
        Returns:
            is_valid: True if model is safe to solve.
            messages: List of warnings or errors found.
        """
        is_valid = True
        messages = []

        # 1. Base entities count
        if not model.nodes:
            messages.append("ERROR: Model contains no finite element nodes.")
            is_valid = False
            return is_valid, messages

        if not model.elements:
            messages.append("ERROR: Model contains no shell elements.")
            is_valid = False

        # 2. Boundary conditions
        if not model.boundary_conditions:
            messages.append("ERROR: No boundary conditions defined. The model will undergo rigid body translation.")
            is_valid = False

        # 3. Load verification
        if not model.loads:
            messages.append("WARNING: No loads applied to the model. Analysis will return zero displacements.")

        # 4. Check for disconnected plate components
        # We can build a simple adjacency graph of nodes and elements to check connectivity.
        # Nodes are connected if they share an element or a spring.
        num_nodes = len(model.nodes)
        parent = list(range(num_nodes))

        def find(i: int) -> int:
            path = []
            while parent[i] != i:
                path.append(i)
                i = parent[i]
            for node in path:
                parent[node] = i
            return i

        def union(i: int, j: int) -> None:
            root_i = find(i)
            root_j = find(j)
            if root_i != root_j:
                parent[root_i] = root_j

        # Connect nodes sharing elements
        for elem in model.elements:
            n_ids = elem.node_ids
            for idx in range(1, len(n_ids)):
                union(n_ids[0], n_ids[idx])

        # Connect nodes sharing spring links
        for spring in model.springs:
            if len(spring.node_ids) == 2:
                union(spring.node_ids[0], spring.node_ids[1])

        # Find unique groups (connected components)
        roots = set(find(i) for i in range(num_nodes))
        
        # A model is connected if all nodes with active elements belong to a component that has a boundary condition.
        # Check which components have boundary conditions
        bc_roots = set()
        for bc in model.boundary_conditions:
            bc_roots.add(find(bc.node_id))

        # Check if any node is isolated from support
        isolated_count = 0
        for i in range(num_nodes):
            root = find(i)
            if root not in bc_roots:
                # Node has no path to a boundary restraint support
                isolated_count += 1

        if isolated_count > 0 and len(model.elements) > 0:
            messages.append(
                f"WARNING: {isolated_count} nodes are structurally isolated from any boundary support. "
                "This may indicate a floating plate mesh or disconnected connection component."
            )
            # We don't mark as invalid, because it could just be weak stabilization springs resolving it,
            # but it is a strong warning.

        return is_valid, messages
