import numpy as np
from typing import List, Dict, Tuple
from steeljoint.domain.project import ConnectionProject
from steeljoint.domain.result import ComponentCheckResult, CheckStatus
from steeljoint.cbfem.model_builder import AnalysisModel
from steeljoint.standards.base import DesignCode
from steeljoint.standards.eurocode.en1993_1_8 import EurocodePreliminary
from steeljoint.standards.aisc.aisc360 import AiscPreliminary

class CBFEMCheckRunner:
    """Extracts FE results for bolts, welds, and plates, and performs design code checks."""

    @staticmethod
    def run_checks(
        project: ConnectionProject,
        model: AnalysisModel,
        U: np.ndarray,
        element_stresses: Dict[int, np.ndarray]
    ) -> List[ComponentCheckResult]:
        """
        Runs design code checks on all joint components.
        """
        # Instantiate design code check engine
        if project.design_code == "AISC-360":
            code: DesignCode = AiscPreliminary()
        else:
            code = EurocodePreliminary()

        results: List[ComponentCheckResult] = []

        # Fast dictionaries
        materials_dict = {m.id: m for m in project.materials}
        bolt_grades_dict = {bg.id: bg for bg in project.bolt_grades}
        plates_dict = {p.id: p for p in project.plates}

        # Create element map for fast lookup
        elem_dict = {elem.id: elem for elem in model.elements}

        # 1. Plate Yield and Plastic Strain checks
        for plate in project.plates:
            elem_ids = model.plate_element_map.get(plate.id, [])
            if not elem_ids:
                continue

            # Find peak von Mises stress and estimated equivalent plastic strain
            max_vm = 0.0
            max_peeq = 0.0
            for eid in elem_ids:
                if eid in element_stresses:
                    # element_stresses is [sigma_x, sigma_y, tau_xy, von_mises]
                    vm = element_stresses[eid][3]
                    max_vm = max(max_vm, vm)
                    
                    elem = elem_dict.get(eid)
                    mat = materials_dict.get(plate.material_id)
                    if elem and mat:
                        peeq = getattr(elem, 'peeq', max(0.0, (vm - mat.fy) / elem.E))
                        max_peeq = max(max_peeq, peeq)

            mat = materials_dict.get(plate.material_id)
            if mat:
                res_yield = code.check_plate_yield(plate, mat, max_vm)
                results.append(res_yield)
                res_peeq = code.check_plate_plastic_strain(plate, mat, max_peeq)
                results.append(res_peeq)

        # 2. Bolt checks (tension, shear, combined, bearing)
        for bolt in project.bolts:
            spring_ids = model.bolt_spring_map.get(bolt.id, [])
            if not spring_ids:
                continue

            total_tension = 0.0
            total_shear_x = 0.0
            total_shear_y = 0.0

            # Calculate forces in bolt springs
            for sid in spring_ids:
                spring = model.springs[sid]
                # node displacement difference
                na, nb = spring.node_ids[0], spring.node_ids[1]
                
                # Global coordinates
                pa = model.nodes[na].to_array()
                pb = model.nodes[nb].to_array()
                
                ua = U[6*na : 6*na+3]
                ub = U[6*nb : 6*nb+3]

                # Deformed nodes
                pa_def = pa + ua
                pb_def = pb + ub
                v_axis = pb_def - pa_def
                length_def = np.linalg.norm(v_axis)
                
                if length_def < 1e-6:
                    ux = np.array([1.0, 0.0, 0.0])
                else:
                    ux = v_axis / length_def

                # Find orthogonal directions
                if abs(ux[0]) < 0.9:
                    ref = np.array([1.0, 0.0, 0.0])
                else:
                    ref = np.array([0.0, 1.0, 0.0])
                uy = np.cross(ux, ref)
                uy = uy / np.linalg.norm(uy)
                uz = np.cross(ux, uy)

                # Displacement difference vector
                du = ub - ua
                
                # Axial deflection
                du_axial = np.dot(du, ux)
                # Shear deflection
                du_shear_y = np.dot(du, uy)
                du_shear_z = np.dot(du, uz)

                # Spring axial force (tension is positive, compression-only is handled in post-checks or linearly here)
                f_axial = spring.k_axial * du_axial
                # Shear force
                f_shear = spring.k_shear * np.sqrt(du_shear_y**2 + du_shear_z**2)

                # Sum up forces
                if f_axial > 0.0:
                    total_tension += f_axial
                total_shear_x += spring.k_shear * du_shear_y
                total_shear_y += spring.k_shear * du_shear_z

            total_shear = np.sqrt(total_shear_x**2 + total_shear_y**2)

            bg = bolt_grades_dict.get(bolt.grade_id)
            if bg:
                results.append(code.check_bolt_tension(bolt, bg, total_tension))
                results.append(code.check_bolt_shear(bolt, bg, total_shear))
                results.append(code.check_bolt_combined(bolt, bg, total_tension, total_shear))

                # Bearing check for each connected plate
                for pid in bolt.connected_plates:
                    plate = plates_dict.get(pid)
                    if plate:
                        results.append(code.check_bearing(bolt, plate, total_shear))

        # 3. Weld checks
        for weld in project.welds:
            spring_ids = model.weld_spring_map.get(weld.id, [])
            if not spring_ids:
                continue

            max_weld_stress = 0.0
            # Calculate peak stress in weld springs
            for sid in spring_ids:
                spring = model.springs[sid]
                na, nb = spring.node_ids[0], spring.node_ids[1]
                
                ua = U[6*na : 6*na+3]
                ub = U[6*nb : 6*nb+3]
                
                # Deformation difference
                du = ub - ua
                
                # spring axis
                pa = model.nodes[na].to_array()
                pb = model.nodes[nb].to_array()
                v_axis = pb - pa
                l_axis = np.linalg.norm(v_axis)
                if l_axis < 1e-6:
                    ux = np.array([1.0, 0.0, 0.0])
                else:
                    ux = v_axis / l_axis

                du_normal = abs(np.dot(du, ux))
                du_shear = np.linalg.norm(du - np.dot(du, ux) * ux)

                f_normal = spring.k_axial * du_normal
                f_shear = spring.k_shear * du_shear

                # Area of spring weld link: a * tributary_length
                # throat thickness: weld.throat_thickness
                # Weld link stiffness was E * a * L_trib / L_def, so spring.k_axial = E * a * L_trib / L_def
                # Effective stress: f_normal / Area = f_normal / (a * L_trib)
                # But we can calculate stresses directly:
                # stress_normal = E * du_normal / L_def
                # stress_shear = G * du_shear / L_def
                L_def = 2.0
                E = 210000.0
                G = E / 2.6
                
                sigma_n = E * du_normal / L_def
                tau_s = G * du_shear / L_def
                
                sig_weld = np.sqrt(sigma_n**2 + 3.0 * tau_s**2)
                max_weld_stress = max(max_weld_stress, sig_weld)

            # Get material of one of the plates
            p_obj = plates_dict.get(weld.connected_plates[0])
            if p_obj:
                mat = materials_dict.get(p_obj.material_id)
                if mat:
                    results.append(code.check_weld(weld, mat, max_weld_stress))

        return results
