"""A non-rolling slider in MuJoCo. All impulses, positions and forces are SI.

No R3 solver, state resets at impacts or post-hoc position clipping. A sphere
with only three slide joints provides a single contact point on each plane.
"""
from functools import lru_cache
import math

import mujoco as mj
from mujoco import rollout
import numpy as np
from scipy.optimize import brentq

HZ = 2000
RADIUS = .03
STIFFNESS = 1_500_000
WALL_IMPEDANCE = ".001 .99 .020 .5 1"


def _surface(name, pos, normal, damping):
    return f"""<geom name="{name}" type="plane" size="2 2 .1" pos="{pos}"
       zaxis="{normal}" priority="1" condim="1" solimp="{WALL_IMPEDANCE}"
       solref="{-STIFFNESS} {-damping}"/>"""


def _xml(hz, mass, mu, gravity, wall, damping, rail_damping, dry=False):
    sides = "" if dry else (
        _surface("left", f"0 {-.105-RADIUS} 0", "0 1 0", rail_damping) +
        _surface("right", f"0 {.105+RADIUS} 0", "0 -1 0", rail_damping) +
        _surface("back", f"{-.55-RADIUS} 0 0", "1 0 0", 7500) +
        _surface("end", f"{1.25+RADIUS} 0 0", "-1 0 0", 7500))
    face = "" if wall is None else _surface(
        "wall", f"{wall+RADIUS} 0 0", "-1 0 0", damping)
    sensor = "" if wall is None else (
        '<sensor><contact name="touch" geom1="puck" geom2="wall" data="found" num="1"/></sensor>')
    floor = "" if dry else '<geom name="floor" type="plane" size="2 2 .1"/>'
    # A separate tangential time scale avoids vertical hopping at launch.
    pair = "" if dry else f"""<contact><pair geom1="floor" geom2="puck" condim="3"
          solref=".001 1" solreffriction=".05 1" solimp=".10 .10 .001"
          friction="{mu} {mu} .005 .0001 .0001"/></contact>"""
    return f"""<mujoco>
        <option timestep="{1/hz}" cone="elliptic" impratio="100" gravity="{gravity}"/>
        <worldbody>
          {floor}{sides}{face}
          <body name="slider" pos="0 0 {RADIUS}">
            <joint type="slide" axis="1 0 0"/>
            <joint type="slide" axis="0 1 0"/>
            <joint type="slide" axis="0 0 1"/>
            <geom type="sphere" size="{RADIUS}" mass="{mass}" name="puck"/>
          </body>
        </worldbody>{pair}{sensor}
    </mujoco>"""


def dry_bounce(damping, velocities, phases, hz=HZ, mass=1.):
    """Separate gravity-free impact rig. Vary where in the step impact occurs."""
    m = mj.MjModel.from_xml_string(_xml(hz, mass, 0, "0 0 0", .9, damping, 0, dry=True))
    v = np.asarray(velocities, float)
    x = np.zeros((len(v), 7))
    x[:, 4] = v
    x[:, 1] = .9 - v * (1 + np.asarray(phases)) / hz
    state, contact = rollout.rollout(m, mj.MjData(m), x, nstep=round(.05*hz))
    if not np.all(np.any(contact[:, :, 0] > 0, axis=1)) or np.any(contact[:, -1, 0]):
        raise RuntimeError("Impact rig did not complete a bounce")
    return -state[:, -1, 4]/v


@lru_cache(maxsize=1)
def calibration():
    # One material curve for all experiments. No task scores, targets or R3 outputs.
    grid = np.r_[.35, np.arange(46, 66) / 100.]
    phases = (np.arange(8)+.5)/8
    velocity = np.full(8, 2.5)
    def coefficient(b):
        return dry_bounce(b, velocity, phases).mean()
    b = [brentq(lambda x: coefficient(x)-e, 50., 1800., xtol=.005) for e in grid]
    return grid, np.array(b)


def wall_damping(e):
    grid, values = calibration()
    if not grid[0] <= e <= grid[-1]:
        raise ValueError("Restitution outside calibrated range")
    return float(np.interp(e, grid, values))


class Track:
    """One immutable physical configuration. New rollout state on every shot."""
    def __init__(self, params, mass, mu, wall, hz=HZ):
        if params["patch"] != 0:
            raise ValueError("T1 excludes spatially varying friction")
        if hz < 1500 or mass <= 0 or mu <= 0:
            raise ValueError("Invalid integration rate or slider")
        self.hz, self.mass, self.wall = hz, mass, wall
        self.yaw = math.radians(params["yaw"])
        theta = math.radians(params["tilt"])
        # Constant horizontal wind acts on this one body, hence F/m.
        g = f"{9.81*math.sin(theta)+params['wind']/mass} 0 {-9.81*math.cos(theta)}"
        self.xml = _xml(hz, mass, mu, g, wall, wall_damping(params["e"]), wall_damping(.35))
        self.model = mj.MjModel.from_xml_string(self.xml)
        self.data = mj.MjData(self.model)

    def trajectories(self, impulses, deadline):
        values = np.asarray(impulses, float)
        nstep = round(deadline*self.hz)
        if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
                or nstep < 1 or abs(deadline-nstep/self.hz) > 1e-10):
            raise ValueError("Invalid shots or unrepresentable deadline")
        # FULLPHYSICS state: time, x, y, z relative to the launch pose, vx, vy, vz.
        initial = np.zeros((len(values), 7))
        initial[:, 4] = values*math.cos(self.yaw)/self.mass
        initial[:, 5] = values*math.sin(self.yaw)/self.mass
        s, sensors = rollout.rollout(self.model, self.data, initial, nstep=nstep)
        if not np.allclose(s[:, -1, 0], deadline, atol=1e-8, rtol=0) or not np.isfinite(s).all():
            raise RuntimeError("MuJoCo rollout diverged or terminated early")
        touch = (sensors[:, :, 0] > 0 if self.wall is not None
                 else np.zeros((len(values), nstep), dtype=bool))
        # MuJoCo sensors sample at the beginning of each step.
        return s, touch

    def shoot(self, impulses, deadline):
        states, touch = self.trajectories(impulses, deadline)
        return states[:, -1, 1].copy(), touch.any(axis=1)
