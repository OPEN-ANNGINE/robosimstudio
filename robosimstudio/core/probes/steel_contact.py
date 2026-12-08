# SPDX-License-Identifier: Apache-2.0
"""Pairwise contact impulses, read out of Newton's Steel solver.

The Steel twin of :mod:`robosimstudio.core.probes.contact`, behind the same query surface
(:class:`~robosimstudio.core.probes.contact.ContactQueries`), so a success test written against the MuJoCo probe
asks a Steel scene the same questions. What differs is where the rows come from:

* **Pairs** are the collision pipeline's own rigid contacts, already in Newton shape indices. There is no geom
  table to map through; :attr:`geom_to_shape` is the identity (rebased to the template for a fleet).
* **Forces** are Steel's ``contact_f`` observable, which the solver fills only when it was staged with
  ``contact_forces=True`` (:class:`robosimstudio.engines.newton.steel.SteelSolver`). Steel reports the force on
  the body of each contact's *first* shape; the query surface wants the impulse on the *second*, MuJoCo's
  convention, so it is negated here, once.
* **Depths** are computed from the contact's two witness points, since Steel keeps no signed distance per row:
  ``n . (p1 - p0) - margin0 - margin1`` with ``n`` from shape 0 to shape 1, negative when the surfaces overlap --
  MuJoCo's sign, which :meth:`ContactQueries.penetrations` flips.

Not the same numbers as the MuJoCo probe on the same scene, and not meant to be: Steel's contacts are hard
constraints, so a resting contact's depth is whatever the position correction left rather than the overlap a
soft contact needs to carry its load; a row Steel dropped for capacity reports zero force; and torsional
friction is not in the reported force at all.
"""

from __future__ import annotations

from typing import Any

import newton
import numpy as np

from ..streams import reading
from .contact import ContactQueries, ContactView

__all__ = ["SteelContactProbe", "SteelFleetContactProbe"]


def _require_forces(solver: Any) -> None:
    if getattr(solver, "contact_observables", None) is None:
        raise NotImplementedError(
            "this scene's Steel solver does not report contact forces, so there is nothing for a contact probe to "
            "read: Steel writes them only into storage allocated before the first captured step. Stage the island "
            'as backend("steel", contact_forces=True) (robosimstudio.engines.newton.steel.SteelSolver); a bare '
            "newton.solvers.SolverSteel named by dotted path has no such storage."
        )


def _rows(solver: Any, model: newton.Model, body_q: np.ndarray, dt: float):
    """This step's live contacts: ``(pairs [n, 2], impulse on each pair's second shape [n, 3], signed gap [n])``."""
    contacts = solver.observed_contacts
    count = min(int(contacts.rigid_contact_count.numpy()[0]), int(solver.contact_observables.contact_f.shape[0]))
    if count == 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0, 3)), np.zeros(0)
    first = np.asarray(contacts.rigid_contact_shape0.numpy()[:count], dtype=np.int32)
    second = np.asarray(contacts.rigid_contact_shape1.numpy()[:count], dtype=np.int32)
    # Steel: force on the first shape's body. The queries: impulse on the second.
    impulses = -np.asarray(solver.contact_observables.contact_f.numpy()[:count, :3], dtype=np.float64) * float(dt)
    normal = np.asarray(contacts.rigid_contact_normal.numpy()[:count], dtype=np.float64)
    shape_body = model.shape_body.numpy()
    points = []
    for shapes, witness in ((first, contacts.rigid_contact_point0), (second, contacts.rigid_contact_point1)):
        local = np.asarray(witness.numpy()[:count], dtype=np.float64)
        bodies = shape_body[shapes]
        pose = body_q[np.maximum(bodies, 0)]
        world = pose[:, :3] + _rotate(pose[:, 3:7], local)
        points.append(np.where((bodies >= 0)[:, None], world, local))  # a static shape's point is in the world
    thickness = np.asarray(contacts.rigid_contact_margin0.numpy()[:count], dtype=np.float64) + np.asarray(
        contacts.rigid_contact_margin1.numpy()[:count], dtype=np.float64
    )
    depths = np.einsum("ij,ij->i", normal, points[1] - points[0]) - thickness
    return np.stack([first, second], axis=1), impulses, depths


def _rotate(quats: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """``vectors`` rotated by Newton's ``(x, y, z, w)`` quaternions, row by row."""
    axis, w = quats[:, :3], quats[:, 3:4]
    cross = np.cross(axis, vectors)
    return vectors + 2.0 * (w * cross + np.cross(axis, cross))


class SteelContactProbe(ContactQueries):
    """This step's contacts of one world, from Steel, keyed by Newton shape index.

    The same life as :class:`~robosimstudio.core.probes.contact.ContactProbe`: one per built scene,
    :meth:`update` once per control step after physics, queries on the host afterwards. It reads the state it is
    handed for the witness points' body poses, so it takes the pipeline rather than a solver alone.

    Args:
        solver: The :class:`~robosimstudio.engines.newton.steel.SteelSolver` stepping the scene, staged with
            ``contact_forces=True``.
        model: The finalized model.
        pipeline: The scene's pipeline; ``pipeline.state_0`` is the step's result.
        world: Which world's contacts to read.

    Raises:
        NotImplementedError: When the solver reports no contact forces.
    """

    def __init__(self, solver: Any, model: newton.Model, pipeline: Any, *, world: int = 0) -> None:
        _require_forces(solver)
        self.solver = solver
        self.model = model
        self.pipeline = pipeline
        self.dt = float(pipeline.sim_dt)
        self.world = int(world)
        self.geom_to_shape = np.arange(int(model.shape_count), dtype=np.int32)
        shape_world = model.shape_world.numpy()
        self._in_world = (shape_world == self.world) | (shape_world < 0)
        self.shape_body = model.shape_body.numpy()
        self.geoms = np.zeros((0, 2), dtype=np.int32)
        """This step's contacting shape pairs, shape ``[n, 2]``. Named as the MuJoCo probe names its geoms."""
        self.impulses = np.zeros((0, 3))
        """Impulse on each pair's second shape [N·s], shape ``[n, 3]``."""
        self.depths = np.zeros(0)
        """Signed gap per pair [m]: negative is overlapping."""
        self.step: int | None = None

    def update(self, step: int | None = None) -> None:
        """Read this step's contacts. Idempotent within a control step, as the MuJoCo probe's is."""
        if step is not None and step == self.step:
            return
        self.step = step
        with reading():
            body_q = np.asarray(self.pipeline.state_0.body_q.numpy(), dtype=np.float64)
            pairs, impulses, depths = _rows(self.solver, self.model, body_q, self.dt)
        mine = self._in_world[pairs[:, 0]] & self._in_world[pairs[:, 1]] if len(pairs) else np.zeros(0, dtype=bool)
        self.geoms, self.impulses, self.depths = pairs[mine], impulses[mine], depths[mine]


class SteelFleetContactProbe:
    """Every world's contacts, from one read of Steel's rows, asked per world.

    The Steel twin of :class:`~robosimstudio.core.probes.contact.FleetContactProbe`: :meth:`update_all` once per
    cadence tick, :meth:`view` one world's rows with shape indices rebased to the template.

    Args:
        solver: The :class:`~robosimstudio.engines.newton.steel.SteelSolver` stepping the fleet.
        model: The replicated model.
        pipeline: The fleet's pipeline.
        worlds: The stride map, for the world of a shape and its template index.

    Raises:
        NotImplementedError: When the solver reports no contact forces.
    """

    def __init__(self, solver: Any, model: newton.Model, pipeline: Any, *, worlds: Any) -> None:
        _require_forces(solver)
        self.solver = solver
        self.model = model
        self.pipeline = pipeline
        self.dt = float(pipeline.sim_dt)
        self.worlds = worlds
        self._stride = int(worlds.shapes_per_world)
        self._template = np.arange(self._stride, dtype=np.int32)
        self.geoms = np.zeros((0, 2), dtype=np.int32)
        self.impulses = np.zeros((0, 3))
        self.depths = np.zeros(0)
        self.worldids = np.zeros(0, dtype=np.int32)
        self.step: int | None = None
        self._views: dict[int, ContactView] = {}

    def update_all(self, step: int | None = None) -> None:
        """Read every world's contacts. Idempotent within a step."""
        if step is not None and step == self.step:
            return
        self.step = step
        self._views.clear()
        with reading():
            body_q = np.asarray(self.pipeline.state_0.body_q.numpy(), dtype=np.float64)
            pairs, self.impulses, self.depths = _rows(self.solver, self.model, body_q, self.dt)
        limit = self._stride * int(self.worlds.num_worlds)
        if len(pairs) and int(pairs.max()) >= limit:
            raise NotImplementedError(
                "a Steel fleet's contacts are split by world from the shape index, and this model has shapes past "
                f"its {int(self.worlds.num_worlds)} worlds' {self._stride} each (a shape shared by every world); "
                "the fleet contact probe does not attribute those rows yet"
            )
        # A pair is within one world, so its first shape names it; the pair is then rebased to the template.
        self.worldids = (pairs[:, 0] // self._stride).astype(np.int32) if len(pairs) else np.zeros(0, dtype=np.int32)
        self.geoms = (pairs % self._stride).astype(np.int32) if len(pairs) else pairs

    def view(self, world: int) -> ContactView:
        """One world's contacts, indexed as a single-world scene's would be."""
        index = int(world)
        cached = self._views.get(index)
        if cached is not None:
            return cached
        rows = self.worldids == index
        view = ContactView(
            geoms=self.geoms[rows],
            impulses=self.impulses[rows],
            depths=self.depths[rows],
            geom_to_shape=self._template,
            dt=self.dt,
        )
        self._views[index] = view
        return view
