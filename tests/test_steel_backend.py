# SPDX-License-Identifier: Apache-2.0
"""The ``steel`` backend: Newton's Steel solver with the two things MuJoCo did in its own data.

What is checked here is the wiring, on a CPU and on a model of two bodies: that the alias resolves to the
wrapper, that a body with ``mujoco:gravcomp`` is held up and one without falls, that a resting box's contact
forces sum to its weight with the sign the contact queries expect, and that parking writes the table the solver
reads. None of it says how a hand holds anything under Steel, or how fast a fleet steps; that needs a GPU and a
scene, and is not here.

The block-step hooks of :mod:`robosimstudio.core.mjdata` are checked beside it, because they moved in the same
Newton release that brought Steel.
"""

from __future__ import annotations

import types
import unittest

import numpy as np

TIER = "fast"

DT = 0.002


def _two_bodies(*, held: bool):
    """A 1 kg box resting on the ground and a small ball in the air, on the CPU: ``(model, box, box_shape, ball)``."""
    import newton
    import warp as wp
    from newton.solvers import SolverMuJoCo

    from robosimstudio.engines.newton.steel import SteelSolver

    builder = newton.ModelBuilder()
    SolverMuJoCo.register_custom_attributes(builder)  # the robot entity always does: it is where gravcomp lives
    SteelSolver.register_custom_attributes(builder)
    builder.add_ground_plane()
    box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.0502), wp.quat_identity()))
    box_shape = builder.add_shape_box(
        box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5)
    )
    ball = builder.add_body(xform=wp.transform((1.0, 0.0, 1.0), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.03, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0))
    if held:
        builder.custom_attributes["mujoco:gravcomp"].values = {ball: 1.0}
    return builder.finalize(device="cpu"), box, box_shape, ball


def _run(model, solver, steps: int):
    import newton

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    if solver.wants_contact_forces:
        solver.observe_contacts(contacts)
    state, other, control = model.state(), model.state(), model.control()
    for _ in range(steps):
        state.clear_forces()
        pipeline.collide(state, contacts)
        solver.step(state, other, control, contacts, DT)
        state, other = other, state
    return state, contacts


class TestTheAliasAndTheArrangement(unittest.TestCase):
    def test_steel_resolves_to_the_wrapper_and_is_not_the_default(self) -> None:
        import robosimstudio as rss
        from robosimstudio.engines.newton.steel import SteelSolver
        from robosimstudio.scene.physics.backends import effective_backend, resolve_backend_class
        from robosimstudio.specs.physics import get_backend

        self.assertIs(resolve_backend_class(rss.backend("steel")), SteelSolver)
        self.assertFalse(get_backend("steel").native_contacts, "Steel solves the collision pipeline's contacts")
        stated = effective_backend(rss.backend("steel")).kwargs()
        for key in ("enable_joint_limits", "enable_joint_friction", "contact_forces"):
            self.assertTrue(stated[key], key)
        self.assertEqual([spec.solver for _, spec in rss.STEEL_500HZ.backends], ["steel"])
        self.assertEqual((rss.STEEL_500HZ.control_hz, rss.STEEL_500HZ.substeps), (50.0, 10))
        self.assertEqual([spec.solver for _, spec in rss.MUJOCO_500HZ.backends], ["mujoco"])
        for stock in (rss.GENERIC, rss.MUJOCO_500HZ, rss.CPU):
            self.assertNotIn("steel", [spec.solver for _, spec in stock.backends])

    def test_a_cpu_build_leaves_joint_friction_out(self) -> None:
        import robosimstudio as rss
        from robosimstudio.scene.physics.backends import effective_backend
        from robosimstudio.scene.physics.devices import on_device

        spec = on_device(rss.backend("steel"), "cpu", owner="arm", domain="articulated")
        self.assertFalse(effective_backend(spec).kwargs()["enable_joint_friction"])
        self.assertTrue(effective_backend(on_device(rss.backend("steel"), "cuda:0", owner="arm", domain="articulated"))
                        .kwargs()["enable_joint_friction"])  # fmt: skip


class TestASceneComposesOnSteel(unittest.TestCase):
    """Composed, not stepped: ``build(warmup=False)`` constructs the solver over the real arm and runs nothing."""

    def test_the_arm_and_a_cube_get_steels_probe_and_parking(self) -> None:
        import robosimstudio as rss
        from robosimstudio.core.probes.steel_contact import SteelContactProbe
        from robosimstudio.engines.newton.steel import SteelSolver
        from robosimstudio.scene.parking import SteelGravcompParking

        scene = rss.Scene(cell="bench_075", physics=rss.STEEL_500HZ, name="steel_composes")
        scene.add(rss.box(name="cube", half=(0.025, 0.025, 0.025), at=(0.2, 0.1, 0.05)))
        scene.add(rss.robot("yam_bimanual"))
        sim = scene.build(warmup=False)
        try:
            program = sim.scene.program
            self.assertIsInstance(program.solver, SteelSolver)
            self.assertIs(program.steel_solver, program.solver)
            self.assertIsNone(program.mujoco_solver)
            self.assertIsNotNone(program.collision, "Steel is handed the collision pipeline's contacts")
            self.assertIs(program.solver.observed_contacts, program.contacts)
            # The YAM's MJCF couples each pair of fingers with a joint equality; the importer turns it into a
            # mimic row, which is what lets Steel be constructed over this arm at all.
            self.assertEqual(int(sim.model.mujoco.equality_constraint_count), 2)
            self.assertGreater(float(program.solver.gravcomp.numpy().sum()), 0.0, "the arm is held up")
            self.assertIsInstance(sim.contacts, SteelContactProbe)
            self.assertIsInstance(sim._make_parking(), SteelGravcompParking)
            self.assertEqual(sim.pipeline.step_count, 0)
        finally:
            sim.close()


class TestGravityCompensation(unittest.TestCase):
    def test_a_held_body_stays_and_an_unheld_one_falls(self) -> None:
        from robosimstudio.engines.newton.steel import SteelSolver

        model, _, _, ball = _two_bodies(held=True)
        solver = SteelSolver(model)
        self.assertIs(solver.gravcomp, model.mujoco.gravcomp, "one table: the model's own attribute")
        state, _ = _run(model, solver, 100)
        self.assertAlmostEqual(float(state.body_q.numpy()[ball][2]), 1.0, places=5)

        model, _, _, ball = _two_bodies(held=False)
        state, _ = _run(model, SteelSolver(model), 100)
        self.assertAlmostEqual(float(state.body_q.numpy()[ball][2]), 1.0 - 0.5 * 9.81 * 0.2**2, places=2)

    def test_off_is_newtons_steel(self) -> None:
        from robosimstudio.engines.newton.steel import SteelSolver

        model, _, _, ball = _two_bodies(held=True)
        solver = SteelSolver(model, gravcomp=False)
        self.assertIsNone(solver.gravcomp)
        state, _ = _run(model, solver, 100)
        self.assertLess(float(state.body_q.numpy()[ball][2]), 0.85)

    def test_parking_writes_the_table_the_solver_reads(self) -> None:
        from robosimstudio.engines.newton.steel import SteelSolver
        from robosimstudio.scene.parking import SteelGravcompParking

        model, box, _, _ = _two_bodies(held=True)
        parking = SteelGravcompParking(SteelSolver(model), model)
        parking.set(0, [box])
        parking.apply()
        self.assertEqual((parking.row(0, box), parking.attribute_row(0, box)), (1.0, 1.0))
        parking.clear()
        parking.apply()
        self.assertEqual(parking.row(0, box), 0.0)
        with self.assertRaisesRegex(NotImplementedError, "gravity compensation"):
            SteelGravcompParking(SteelSolver(model, gravcomp=False), model)


class TestContactForces(unittest.TestCase):
    def test_a_resting_box_reads_its_weight_with_the_queries_sign(self) -> None:
        from robosimstudio.core.probes.steel_contact import SteelContactProbe
        from robosimstudio.engines.newton.steel import SteelSolver

        model, box, box_shape, _ = _two_bodies(held=True)
        solver = SteelSolver(model, contact_forces=True)
        state, _ = _run(model, solver, 400)
        weight = float(model.body_mass.numpy()[box]) * 9.81
        first, second, force = solver.contact_rows()
        self.assertGreater(len(first), 0)
        # Steel reports the force on the body of each row's first shape: here the ground, pushed down.
        self.assertEqual((set(first.tolist()), set(second.tolist())), ({0}, {box_shape}))
        self.assertAlmostEqual(float(force[:, 2].sum()), -weight, delta=0.01 * weight)

        probe = SteelContactProbe(solver, model, types.SimpleNamespace(state_0=state, sim_dt=DT))
        probe.update(0)
        ground = [int(s) for s in np.flatnonzero(model.shape_body.numpy() < 0)]
        pushed = probe.pairwise_force([box_shape], ground)
        self.assertAlmostEqual(float(pushed[2]), weight, delta=0.01 * weight)  # what pushes the box away: up
        self.assertTrue(probe.in_contact([box_shape], ground))
        self.assertLess(float(np.abs(probe.depths).max()), 1.0e-4, "a hard contact rests at its surfaces")
        solver.check_constraint_capacity()

    def test_a_solver_that_reports_none_says_so(self) -> None:
        from robosimstudio.core.probes.steel_contact import SteelContactProbe
        from robosimstudio.engines.newton.steel import SteelSolver

        model, *_ = _two_bodies(held=True)
        solver = SteelSolver(model)
        with self.assertRaisesRegex(RuntimeError, "contact_forces=True"):
            solver.contact_rows()
        with self.assertRaisesRegex(NotImplementedError, "contact_forces=True"):
            SteelContactProbe(solver, model, types.SimpleNamespace(state_0=model.state(), sim_dt=DT))
        with self.assertRaisesRegex(ValueError, "no collision pipeline"):
            solver.observe_contacts(None)


class TestTheBlockStepHooksOnEitherNewton(unittest.TestCase):
    """:mod:`robosimstudio.core.mjdata` reads the sync interval where each Newton keeps it, without the 1.8 warning."""

    def test_the_interval_is_read_from_the_instance(self) -> None:
        from robosimstudio.core import mjdata

        class Newton17:
            def __init__(self) -> None:
                self.update_data_interval = 3

        class Newton18:
            def __init__(self) -> None:
                self._update_data_interval = 1

            @property
            def update_data_interval(self) -> int:
                raise AssertionError("reading the public attribute warns on Newton 1.8")

        self.assertEqual(mjdata._data_interval(Newton17()), 3)
        self.assertEqual(mjdata._data_interval(Newton18()), 1)
        self.assertIsNone(mjdata._data_interval(object()))

    def test_a_welded_kinematic_root_keeps_the_substep_loop(self) -> None:
        from robosimstudio.core import mjdata

        self.assertFalse(mjdata._welds_a_kinematic_root(object()), "Newton 1.7 has no weld")
        solver = types.SimpleNamespace(_update_kinematic_weld_references=lambda: None, _kinematic_weld_eq=None)
        self.assertFalse(mjdata._welds_a_kinematic_root(solver))
        solver._kinematic_weld_eq = object()
        solver._kinematic_weld_eq_np = np.array([0, 2])
        solver.mj_data = types.SimpleNamespace(eq_active=np.array([0, 1, 0], dtype=np.uint8))
        self.assertFalse(mjdata._welds_a_kinematic_root(solver), "welds exist and none is active")
        solver.mj_data.eq_active[2] = 1
        self.assertTrue(mjdata._welds_a_kinematic_root(solver))
        del solver.mj_data
        self.assertTrue(mjdata._welds_a_kinematic_root(solver), "unreadable: Newton's own step")


if __name__ == "__main__":
    unittest.main()
