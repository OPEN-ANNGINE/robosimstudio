# SPDX-License-Identifier: Apache-2.0
"""Newton's Steel solver behind the backend constructor contract, with the two things the substep loop cannot hand it.

:class:`newton.solvers.SolverSteel` (experimental in Newton 1.8) integrates articulations in joint coordinates and
solves contacts, joint limits and joint friction as rows of a projected Gauss-Seidel sweep. It reads the model and the
collision pipeline's contacts as every Newton solver does, so it composes like one. :class:`SteelSolver` is that
solver with two additions, both of them things MuJoCo did inside its own data and Steel does not do at all:

**Gravity compensation.** MuJoCo holds a body with ``gravcomp="1"`` up by itself (``body_gravcomp``, read from the
``mujoco:gravcomp`` attribute every robot here authors). Steel has no such row; an arm staged on it would sag. So each
:meth:`SteelSolver.step` first adds ``-gravcomp * m * g`` at each body's centre of mass to the input state's
``body_f``, which is the same force MuJoCo's passive pass applies. The table is :attr:`SteelSolver.gravcomp`, one
value per body of the replicated model, so it is per world already; parking writes it
(:class:`robosimstudio.scene.parking.SteelGravcompParking`).

**The step's contact forces.** MuJoCo keeps them in its own data, where a probe reads them afterwards. Steel reports
them only into an observable container passed to ``step`` -- and the executor's stepping line passes none. With
``contact_forces=True`` the solver allocates the container against the scene's contact buffer
(:meth:`SteelSolver.observe_contacts`, which the composer calls before anything is captured) and passes it itself.

What is *not* the same physics as the ``mujoco`` backend, by construction, and is nobody's bug:

* contacts are hard constraints. A shape's ``ke`` / ``kd`` (the ``solref`` MuJoCo derives from them) are not read;
* friction is an exact Coulomb disk held by friction anchors. There is no ``impratio`` and no ``cone`` to choose;
* a finger coupling authored as a MuJoCo joint equality is a hard mimic row (the MJCF importer converts it), not a
  soft constraint with a ``solref``;
* joint friction (``frictionloss``) is a row only with ``enable_joint_friction=True``, and only on CUDA;
* joint limits are enforced only with ``enable_joint_limits=True``;
* free bodies get Steel's default angular damping (0.05 1/s) unless ``steel:rigid_body_angular_damping`` says
  otherwise;
* rows beyond the per-world capacities are dropped and flagged in ``constraint_overflow``; call
  ``check_constraint_capacity()`` outside a captured step to find out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
from newton.solvers import SolverSteel

__all__ = ["SteelSolver"]


@wp.kernel
def _hold_against_gravity(
    gravcomp: wp.array(dtype=wp.float32),
    body_mass: wp.array(dtype=wp.float32),
    body_world: wp.array(dtype=wp.int32),
    gravity: wp.array(dtype=wp.vec3),
    body_f: wp.array(dtype=wp.spatial_vector),
):
    body = wp.tid()
    share = gravcomp[body]
    if share == 0.0:
        return
    world = body_world[body]
    if world < 0:
        world = gravity.shape[0] - 1  # a global body: the model's last gravity row
    force = -share * body_mass[body] * gravity[world]
    # body_f is a wrench at the centre of mass in the world frame, force first: a weight needs no torque.
    body_f[body] = body_f[body] + wp.spatial_vector(force, wp.vec3(0.0, 0.0, 0.0))


class SteelSolver(SolverSteel):
    """:class:`newton.solvers.SolverSteel` with gravity compensation and a contact-force readout.

    Args:
        model: The model to step.
        gravcomp: Hold each body up by its ``mujoco:gravcomp`` share of its weight, as MuJoCo does. Off leaves
            Steel as Newton ships it, and an arm authored for MuJoCo's gravity compensation sags.
        contact_forces: Report each rigid contact's solved force every step (:attr:`contact_observables`). The
            composer allocates the storage against the scene's contact buffer; a caller driving the solver
            itself calls :meth:`observe_contacts` before capturing a graph.
        **options: :class:`newton.solvers.SolverSteel`'s own constructor options, verbatim.
    """

    def __init__(self, model: Any, *, gravcomp: bool = True, contact_forces: bool = False, **options: Any) -> None:
        super().__init__(model, **options)
        self.wants_contact_forces = bool(contact_forces)
        """Whether the composer should call :meth:`observe_contacts` with the scene's contact buffer."""
        self.contact_observables: Any = None
        """The container :meth:`step` fills, or ``None`` until :meth:`observe_contacts` has run.

        ``contact_observables.contact_f[i]`` is the force [N] of rigid contact ``i`` of the buffer it was
        allocated against **on the body of the contact's shape 0**, world frame, force in the first three
        components and zero torque. That is the opposite end to MuJoCo's convention, which reports the force on
        the pair's second geom. Rows at or past ``rigid_contact_count`` are zero, as are rows Steel dropped for
        capacity."""
        self.observed_contacts: Any = None
        """The contact buffer :attr:`contact_observables` is indexed by: the scene's own."""
        self.gravcomp: Any = None
        """Share of each body's weight held up, ``float32[body_count]``, or ``None`` with ``gravcomp=False``.

        The model's ``mujoco:gravcomp`` array itself where the model has one, so a write to either is one
        write; a fresh array of zeros otherwise. Read every step."""
        if gravcomp and int(model.body_count):
            authored = getattr(getattr(model, "mujoco", None), "gravcomp", None)
            if authored is not None and tuple(authored.shape) == (int(model.body_count),):
                self.gravcomp = authored
            else:
                self.gravcomp = wp.zeros(int(model.body_count), dtype=wp.float32, device=model.device)

    # ------------------------------------------------------------ contact forces
    def observe_contacts(self, contacts: Any) -> bool:
        """Allocate the contact-force storage against ``contacts``; every later :meth:`step` fills it.

        Before a CUDA graph is captured: a captured step replays the launches it was captured with, and a
        container allocated afterwards is one they never write. A caller that turns this on later invalidates
        the pipeline's graph (``pipeline.invalidate_graph()``).

        Returns:
            Whether storage was allocated by this call (``False`` when it already was, for the same buffer).

        Raises:
            ValueError: Without a contact buffer, or with a different one than it was allocated for.
        """
        if contacts is None:
            raise ValueError(
                "Steel reports contact forces into storage sized by the scene's rigid contact buffer, and this "
                "scene has none (no collision pipeline was composed for the island)"
            )
        if self.contact_observables is not None:
            if self.observed_contacts is not contacts:
                raise ValueError("contact forces are already observed against another contact buffer")
            return False
        self.contact_observables = self.observables({SolverSteel.ObservableKind.CONTACT_F}, contacts=contacts)
        self.observed_contacts = contacts
        self.wants_contact_forces = True
        return True

    def contact_rows(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The last step's contacts on the host: ``(shape0 [n], shape1 [n], force on shape 0's body [n, 3])``.

        Three device-to-host copies of the live rows. Newton shape indices of the replicated model.

        Raises:
            RuntimeError: When contact forces are not observed.
        """
        observed = self.contact_observables
        if observed is None:
            raise RuntimeError(
                "this Steel solver does not report contact forces: stage it with contact_forces=True, or call "
                "observe_contacts(contacts) before the first captured step"
            )
        contacts = self.observed_contacts
        count = min(int(contacts.rigid_contact_count.numpy()[0]), int(observed.contact_f.shape[0]))
        if count == 0:
            return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), np.zeros((0, 3))
        return (
            np.asarray(contacts.rigid_contact_shape0.numpy()[:count], dtype=np.int32),
            np.asarray(contacts.rigid_contact_shape1.numpy()[:count], dtype=np.int32),
            np.asarray(observed.contact_f.numpy()[:count, :3], dtype=np.float64),
        )

    # ---------------------------------------------------------------------- step
    def step(self, state_in: Any, state_out: Any, control: Any, contacts: Any, dt: float, *, observables: Any = None):
        if self.gravcomp is not None and state_in.body_f is not None:
            model = self.model
            wp.launch(
                _hold_against_gravity,
                dim=int(model.body_count),
                inputs=[self.gravcomp, model.body_mass, model.body_world, model.gravity],
                outputs=[state_in.body_f],
                device=model.device,
            )
        if observables is None and contacts is not None:
            # Only for the buffer it was sized by: a coupler stepping this solver with contacts of its own
            # gets Steel's plain step.
            if self.contact_observables is not None and self.observed_contacts is contacts:
                observables = self.contact_observables
        return super().step(state_in, state_out, control, contacts, dt, observables=observables)
