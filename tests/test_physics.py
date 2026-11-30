"""Physics and geometry checks; this process imports NGSolve, never Torch."""
from dataclasses import replace
import copy
import math
import unittest
import numpy as np
from src.config import Settings
from src.fem.convection import convection
from src.fem.geometry import hole_boundary, area_perimeter, case_boundaries, case_sdf, geometry_key
from src.fem.solver import solve_case
from src.data.generate import case_plan


class PhysicsTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(Nx=32, Ny=24, cpu_threads=1, curved_boundary_segments=48)

    def test_smooth_colebrook_residual_and_user_gnielinski_equation(self):
        result = convection(self.cfg, .03, math.pi*.01**2/4, math.pi*.01)
        Re, Pr, f = result['Re'], result['Pr'], result['friction_factor_Darcy']
        self.assertAlmostEqual(1/math.sqrt(f)+2*math.log10(2.51/(Re*math.sqrt(f))), 0, places=12)
        expected = (f/8)*(Re-1000)*Pr/(1+12.7*math.sqrt(f/8)*(Pr**(2/3)-1))
        self.assertAlmostEqual(result['Nu'], expected, places=12)
        self.assertAlmostEqual(result['h_W_m2K'], expected*.24867/.01, places=9)
        self.assertAlmostEqual(Pr, .6531123175292557)
        with self.assertRaisesRegex(ValueError, 'turbulent'):
            convection(self.cfg, 1e-6, .0001, .04)

    def test_rounded_outline_area_perimeter_and_fixed_radius(self):
        hole = {'family': 'rectangle', 'width': .012, 'height': .008, 'corner_radius': .001,
                'cx': .018, 'cy': .0105, 'rotation': .3}
        area, perimeter = area_perimeter(hole_boundary(hole, 256))
        self.assertAlmostEqual(area, .012*.008-(4-math.pi)*.001**2, delta=5e-10)
        self.assertAlmostEqual(perimeter, 2*(.012+.008)-2*(4-math.pi)*.001, delta=1e-6)

    def test_two_hole_permutation_clearance_and_same_family(self):
        case = next(case for _, case in case_plan(self.cfg, 'circle', 3, 'ood', 2))
        boundaries = case_boundaries(self.cfg, case)
        self.assertEqual(len(boundaries), 2)
        reverse = copy.deepcopy(case)
        reverse['holes'].reverse()
        self.assertEqual(geometry_key(case), geometry_key(reverse))
        x = np.array([h['cx'] for h in case['holes']])
        y = np.array([h['cy'] for h in case['holes']])
        self.assertTrue(np.all(case_sdf(x, y, boundaries) < 0))
        bad = copy.deepcopy(case)
        bad['holes'][1] = dict(bad['holes'][0])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            case_boundaries(self.cfg, bad)
        bad['holes'][1]['family'] = 'rectangle'
        with self.assertRaisesRegex(ValueError, 'same family'):
            case_boundaries(self.cfg, bad)

    def test_both_families_id_ood_heat_balance_and_flux_linearity(self):
        for family in ('circle', 'rectangle'):
            for count in (1, 2):
                with self.subTest(family=family, hole_count=count):
                    case = next(case for _, case in case_plan(self.cfg, family, 2, 'test' if count == 1 else 'ood', count))
                    low = solve_case(self.cfg, dict(case, heat_flux=2e5))
                    high = solve_case(self.cfg, dict(case, heat_flux=5e5))
                    mask = low['mask'] > .5
                    self.assertLess(float(low['heat_balance_relative'][0]), 1e-9)
                    np.testing.assert_allclose(high['temp_physical'][mask]-300,
                                               2.5*(low['temp_physical'][mask]-300), atol=2e-4, rtol=2e-6)
                    self.assertTrue(np.isfinite(low['temperature']).all())

    def test_halton_prefix_and_turbulent_case_range(self):
        for family in ('circle', 'rectangle'):
            small = list(case_plan(self.cfg, family, 2, 'train'))[:2]
            large = list(case_plan(self.cfg, family, 4, 'train'))[:2]
            self.assertEqual(small, large)
            for _, case in small:
                for points in case_boundaries(self.cfg, case):
                    for mass in (.01, .1):
                        result = convection(self.cfg, mass, *area_perimeter(points))
                        self.assertGreater(result['Re'], 3000)


if __name__ == '__main__':
    unittest.main()
