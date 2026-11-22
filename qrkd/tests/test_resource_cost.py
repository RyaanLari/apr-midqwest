"""Known-answer unit checks for occurrence and reuse accounting."""

import unittest

from qrkd.resource_cost import Circuit, dense_work_counts, pair_inventory, scenario, shift_schedule


class ResourceCostChecks(unittest.TestCase):
    def test_diagonals_reversals_and_duplicate_occurrences(self):
        pairs = pair_inventory([(0, 1), (1, 0), (0, 1), (0, 0), (1, 2), (2, 2)], 4)
        self.assertEqual((pairs.occurrences, pairs.ordered_unique, pairs.unordered_nonself_unique), (6, 5, 2))
        self.assertEqual((pairs.diagonal_occurrences, pairs.endpoint_occurrences, pairs.distinct_endpoint_rows), (2, 12, 3))
        circuit = Circuit(4, 2, 1, "overlap")
        self.assertEqual((circuit.angle_coordinates, circuit.rotation_occurrences, circuit.staircase_cnot_per_branch),
                         (4, 8, 3))
        shared = shift_schedule(circuit, pairs, 64)
        ordered = shift_schedule(circuit, pairs, 64, overlap_pair_policy="per_occurrence")
        self.assertEqual((shared.student_settings, shared.teacher_target_settings), (66, 2))
        self.assertEqual((ordered.student_settings, ordered.teacher_target_settings), (132, 4))
        self.assertEqual(shared.budget(shared.student_settings)["logical_cnot_instances"], 66 * 64 * 6)

    def test_projected_d1_and_reuse(self):
        pairs = pair_inventory([(a, b) for a in range(24) for b in range(a + 1, 24)], 24)
        projected = shift_schedule(Circuit(4, 2, 2, "projected_xyz_d1"), pairs, 64)
        counts = scenario(projected, students=1, steps_each=10, teacher_builds=1)
        self.assertEqual((projected.student_settings, projected.teacher_target_settings), (2448, 72))
        self.assertEqual(counts["total"]["shots"], 1_571_328)
        self.assertIsNone(counts["physical_execution_seconds"])
        with self.assertRaisesRegex(ValueError, "balanced XYZ"):
            projected.budget(1)

    def test_only_diagonal_global_has_no_settings(self):
        pairs = pair_inventory([(0, 0), (0, 0)], 2)
        schedule = shift_schedule(Circuit(1, 2, 1, "overlap"), pairs, 64)
        self.assertEqual((schedule.student_settings, schedule.teacher_target_settings), (0, 0))
        self.assertEqual(schedule.templates, 0)

    def test_input_validation_and_empty_dense_counts(self):
        pairs = pair_inventory([], 0)
        self.assertEqual(dense_work_counts(pairs, n_qubits=4, repetitions=2, feature_width=192,
                                           element_bytes=4)["one_final_state_batch_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "outside"):
            pair_inventory([(0, 1)], 1)
        with self.assertRaisesRegex(ValueError, "off-diagonal"):
            shift_schedule(Circuit(4, 2, 2, "projected_xyz_d1"), pair_inventory([(0, 0)], 3), 64)


if __name__ == "__main__":
    unittest.main()
