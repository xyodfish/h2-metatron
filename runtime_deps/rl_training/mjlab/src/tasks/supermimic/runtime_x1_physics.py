"""Runtime X1 physics and geometry with x1-description torque-speed curves.

The source of truth is Runtime e009d06 hardware.yaml and drive_limits.cpp.
Double-precision analytic derivatives preserve its finite-difference workspace.
"""

import numpy as np
import warp as wp

from .runtime_x1 import configuration, gap_name, load_name, motor_curves, joint_curve, SERIAL


@wp.struct
class Chain:
    center: wp.vec3d
    u: wp.vec3d
    v: wp.vec3d
    anchor: wp.vec3d
    radius: wp.float64
    length: wp.float64
    neutral: wp.float64
    scale: wp.float64


@wp.struct
class Mechanism:
    axis0: wp.vec3d
    axis1: wp.vec3d
    origin0: wp.vec3d
    origin1: wp.vec3d
    sign: wp.vec2
    zero: wp.vec2
    lower: wp.vec2
    upper: wp.vec2
    motors: wp.vec2
    joints: wp.vec2
    qadr: wp.vec2i
    vadr: wp.vec2i
    ctrl: wp.vec2i
    reference: wp.mat22
    curve: wp.vec4


@wp.func
def rotate(axis: wp.vec3d, angle: wp.float64, x: wp.vec3d):
    c = wp.cos(angle)
    s = wp.sin(angle)
    return c*x + s*wp.cross(axis, x) + (wp.float64(1.)-c)*axis*wp.dot(axis, x)


@wp.func
def chain_derivatives(m: Mechanism, c: Chain, position: wp.vec2, velocity: wp.vec2):
    q = wp.vec2d(wp.cw_mul(position-m.zero, m.sign))
    v = wp.vec2d(wp.cw_mul(velocity, m.sign))
    rotated = rotate(m.axis1, q[1], c.anchor)
    local = m.origin1 + rotated
    point = m.origin0 + rotate(m.axis0, q[0], local)
    delta = point - c.center
    aa = wp.dot(delta, c.u)
    bb = wp.dot(delta, c.v)
    amplitude = wp.sqrt(aa*aa+bb*bb)
    ratio = (wp.dot(delta, delta)+c.radius*c.radius-c.length*c.length) / wp.max(
        wp.float64(2.)*c.radius*amplitude, wp.float64(1.e-20))
    phase = wp.atan2(bb, aa)
    offset = wp.acos(wp.clamp(ratio, wp.float64(-1.), wp.float64(1.)))
    plus = wp.atan2(wp.sin(phase+offset-c.neutral), wp.cos(phase+offset-c.neutral))
    minus = wp.atan2(wp.sin(phase-offset-c.neutral), wp.cos(phase-offset-c.neutral))
    angle = c.neutral + wp.where(wp.abs(plus) <= wp.abs(minus), plus, minus)
    crank = c.radius*(c.u*wp.cos(angle)+c.v*wp.sin(angle))
    tangent = c.radius*(-c.u*wp.sin(angle)+c.v*wp.cos(angle))
    rod = delta-crank
    denominator = wp.dot(rod, tangent)
    valid = (amplitude > wp.float64(1.e-12)
             and wp.abs(ratio) <= wp.float64(1.+1.e-9)
             and wp.abs(denominator) >= wp.float64(1.e-9))
    # Runtime's central-difference Jacobian rejects a point when either side
    # of its 1e-6 rad stencil leaves the workspace. Preserve that domain even
    # though our derivative is analytic; a center-only test admits dead centers.
    for axis in range(2):
        for direction in range(2):
            probe = q
            probe[axis] += wp.float64(1.e-6) * wp.float64(2*direction-1)
            probe_point = m.origin0 + rotate(
                m.axis0, probe[0], m.origin1 + rotate(m.axis1, probe[1], c.anchor))
            probe_delta = probe_point - c.center
            pa = wp.dot(probe_delta, c.u)
            pb = wp.dot(probe_delta, c.v)
            amplitude_probe = wp.sqrt(pa*pa+pb*pb)
            constant_probe = (wp.dot(probe_delta, probe_delta)+c.radius*c.radius-c.length*c.length) / (
                wp.float64(2.)*c.radius)
            valid = (valid and amplitude_probe > wp.float64(1.e-12)
                     and wp.abs(constant_probe) <= amplitude_probe*wp.float64(1.+1.e-9))

    safe = wp.where(valid, denominator, wp.float64(1.))
    dp = rotate(m.axis0, q[0], wp.cross(m.axis0, local))
    dr = rotate(m.axis0, q[0], wp.cross(m.axis1, rotated))
    row = wp.vec2d(wp.dot(rod, dp)/safe, wp.dot(rod, dr)/safe)
    point_v = dp*v[0]+dr*v[1]
    point_a = rotate(m.axis0, q[0],
        wp.cross(m.axis0, wp.cross(m.axis0, local))*v[0]*v[0]
        + wp.float64(2.)*wp.cross(m.axis0, wp.cross(m.axis1, rotated))*v[0]*v[1]
        + wp.cross(m.axis1, wp.cross(m.axis1, rotated))*v[1]*v[1])
    theta_v = wp.dot(row, v)
    rod_v = point_v-tangent*theta_v
    bias = (wp.dot(rod_v, rod_v)+wp.dot(rod, point_a+crank*theta_v*theta_v))/safe
    for k in range(2):
        valid = valid and wp.isfinite(position[k]) and position[k]-m.zero[k] >= m.lower[k] and position[k]-m.zero[k] <= m.upper[k]

    return wp.vec2(wp.cw_mul(row, wp.vec2d(m.sign))*c.scale), float(bias*c.scale), valid


@wp.func
def mechanism_jacobian(m: Mechanism, a: Chain, b: Chain, q: wp.vec2, v: wp.vec2):
    ja, ba, va = chain_derivatives(m, a, q, v)
    jb, bb, vb = chain_derivatives(m, b, q, v)
    jac = wp.mat22(ja[0], ja[1], jb[0], jb[1])
    valid = va and vb and wp.abs(wp.determinant(jac)) > 1.e-12
    return jac, wp.vec2(ba, bb), valid


@wp.func
def curve_limit(velocity: float, effort: float, curve: wp.vec4):
    maximum = curve[3]
    if velocity*effort > 0.:
        maximum = curve[2]

    return maximum*wp.clamp((curve[1]-wp.abs(velocity))/wp.max(curve[1]-curve[0], 1.e-6), 0., 1.)


@wp.kernel
def limit_pairs(mechanisms: wp.array[Mechanism], chains: wp.array2d[Chain],
                qpos: wp.array2d[float], qvel: wp.array2d[float], ctrl: wp.array2d[float], invalid: wp.array2d[bool]):
    world, pair = wp.tid()
    m = mechanisms[pair]
    q = wp.vec2(qpos[world, m.qadr[0]], qpos[world, m.qadr[1]])
    jac, bias, valid = mechanism_jacobian(m, chains[pair, 0], chains[pair, 1], q, wp.vec2(0.))
    if not valid:
        jac = m.reference

    requested = wp.vec2(ctrl[world, m.ctrl[0]], ctrl[world, m.ctrl[1]])
    motor = wp.transpose(wp.inverse(jac))*requested
    motor_velocity = jac*wp.vec2(qvel[world, m.vadr[0]], qvel[world, m.vadr[1]])
    factor = float(1.)
    for i in range(2):
        limit = wp.min(m.motors[i], curve_limit(motor_velocity[i], motor[i], m.curve))
        if wp.abs(motor[i]) > limit:
            factor = wp.min(factor, limit/wp.abs(motor[i]))

        if wp.abs(requested[i]) > m.joints[i]:
            factor = wp.min(factor, m.joints[i]/wp.abs(requested[i]))

    for i in range(2):
        ctrl[world, m.ctrl[i]] = factor*requested[i]

    invalid[world, pair] = invalid[world, pair] or not valid


@wp.kernel
def evaluate_geometry(mechanisms: wp.array[Mechanism], chains: wp.array2d[Chain],
                      positions: wp.array2d[wp.vec2], velocities: wp.array2d[wp.vec2],
                      jacobians: wp.array2d[wp.mat22], biases: wp.array2d[wp.vec2],
                      valid: wp.array2d[bool]):
    world, pair = wp.tid()
    jac, bias, ok = mechanism_jacobian(mechanisms[pair], chains[pair, 0], chains[pair, 1],
                                     positions[world, pair], velocities[world, pair])
    jacobians[world, pair] = jac
    biases[world, pair] = bias
    valid[world, pair] = ok


def mechanisms(model, prefix=''):
    """Resolve the same joint order, calibration and limits as Runtime."""
    hardware = configuration()['hardware']
    limits = {m['name']: float(m['maximum_torque_nm'])
              for group in hardware['can']['groups'] for m in group['motors']}
    result, all_chains = [], []
    for kind, section in (
        ('left_ankle', hardware['ankles']['left']),
        ('right_ankle', hardware['ankles']['right']),
        ('waist', hardware['waist']), ('neck', hardware['neck']),
    ):
        geom = section['geometry']
        calibration = section['calibration']
        if calibration['status'] != 'valid':
            raise ValueError(f'{kind}: Runtime calibration is not valid')

        cal = calibration['result']
        native_axes = ('pitch', 'roll') if 'ankle' in kind else ('roll', 'pitch')
        m = Mechanism()
        for i, axis in enumerate(native_axes):
            item = geom['joints'][axis]
            unit = np.asarray(item['axis'], dtype=float)
            unit /= np.linalg.norm(unit)
            setattr(m, f'axis{i}', wp.vec3d(*unit))
            setattr(m, f'origin{i}', wp.vec3d(*item['origin_in_parent']))

        m.sign = wp.vec2(1., -1. if kind == 'waist' else 1.)
        m.zero = wp.vec2(*cal['joint_zero_rad'])
        m.lower = wp.vec2(*(float(x)-.05 for x in geom['limits']['lower']))
        m.upper = wp.vec2(*(float(x)+.05 for x in geom['limits']['upper']))
        m.motors = wp.vec2(*(limits[name] for name in section['motor_names']))
        js = [model.joint(prefix+name) for name in section['joint_names']]
        m.qadr = wp.vec2i(*(int(j.qposadr[0]) for j in js))
        m.vadr = wp.vec2i(*(int(j.dofadr[0]) for j in js))
        m.ctrl = wp.vec2i(*(int(np.flatnonzero(model.actuator_trnid[:, 0] == j.id)[0]) for j in js))
        m.joints = wp.vec2(*(float(model.jnt_actfrcrange[j.id, 1]) for j in js))
        cs = []
        for i, key in enumerate(('motor_a', 'motor_b')):
            item = geom['chains'][key]
            c = Chain()
            for field, name in (('center', 'motor_center'), ('u', 'crank_u'), ('v', 'crank_v'), ('anchor', 'foot_anchor')):
                setattr(c, field, wp.vec3d(*item[name]))

            c.radius = float(item['crank_length'])
            c.length = float(item['rod_length'])
            c.neutral = float(item['neutral_angle_rad'])
            c.scale = float(cal['direction'][i])*float(cal['gear_ratio'][i])
            cs.append(c)

        m.curve = wp.vec4(*motor_curves()['ankle' if 'ankle' in kind else kind])
        result.append(m)
        all_chains.append(cs)

    return result, all_chains


Vec5 = wp.types.vector(length=5, dtype=wp.float32)
Vec7 = wp.types.vector(length=7, dtype=wp.float32)


@wp.struct
class Direct:
    drive: int
    gap: int
    coefficients: Vec5


@wp.struct
class ParallelPhysics:
    gap_qadr: wp.vec2i
    gap_vadr: wp.vec2i
    inertia: wp.vec2
    axis_friction: wp.mat22
    chain_a: wp.vec4
    chain_b: wp.vec4
    posture: Vec5
    # Convert native mechanism order to logical [pitch, roll] for friction.
    logical: wp.mat22


@wp.func
def nonlinear_friction(v: float, fc: float, fs: float, vs: float, eps: float):
    ratio = v/vs
    sign_over_v = float(1.)/eps
    if wp.abs(v) > 1.e-8:
        sign_over_v = wp.tanh(v/eps)/v

    b = (fc+fs*wp.exp(-ratio*ratio))*sign_over_v
    return b*v, b


@wp.func
def add_matrix(out: wp.array3d[float], addresses: wp.array2d[int], sparse: bool,
               world: int, row: int, col: int, value: float):
    if sparse:
        if row >= col:
            wp.atomic_add(out, world, 0, addresses[row, col], value)

    else:
        wp.atomic_add(out, world, row, col, value)


@wp.kernel
def direct_physics(direct: wp.array[Direct], eps: float,
                   velocity: wp.array2d[float], force: wp.array2d[float], scale: wp.array2d[float],
                   addresses: wp.array2d[int], sparse: bool, secant: wp.array3d[float]):
    world, index = wp.tid()
    a = direct[index]
    v = velocity[world, a.drive] + velocity[world, a.gap]
    c = a.coefficients
    fc = c[0]
    fs = c[2]
    if v < 0.:
        fc = c[1]
        fs = c[3]

    resistance, b = nonlinear_friction(v, fc, fs, c[4], eps)
    resistance *= scale[world, a.drive]
    b *= scale[world, a.drive]
    ids = wp.vec2i(a.drive, a.gap)
    for i in range(2):
        force[world, ids[i]] -= resistance
        for j in range(2):
            add_matrix(secant, addresses, sparse, world, ids[i], ids[j], b)


@wp.kernel
def parallel_physics(mechanisms: wp.array[Mechanism], chains: wp.array2d[Chain],
                     physics: wp.array[ParallelPhysics], eps: float,
                     qpos: wp.array2d[float], qvel: wp.array2d[float],
                     force: wp.array2d[float], mass: wp.array3d[float],
                     addresses: wp.array2d[int], sparse: bool, secant: wp.array3d[float],
                     invalid: wp.array2d[bool], scale: wp.array2d[float], inertia_scale: wp.array2d[float]):
    world, pair = wp.tid()
    m = mechanisms[pair]
    a = physics[pair]
    q = wp.vec2(qpos[world, m.qadr[0]], qpos[world, m.qadr[1]])
    v = wp.vec2(qvel[world, m.vadr[0]], qvel[world, m.vadr[1]])
    load_q = q + wp.vec2(qpos[world, a.gap_qadr[0]], qpos[world, a.gap_qadr[1]])
    load_v = v + wp.vec2(qvel[world, a.gap_vadr[0]], qvel[world, a.gap_vadr[1]])
    jac, bias, valid = mechanism_jacobian(m, chains[pair, 0], chains[pair, 1], q, v)
    if not valid:
        jac = m.reference
        bias = wp.vec2(0.)

    friction_jac, unused, load_valid = mechanism_jacobian(m, chains[pair, 0], chains[pair, 1], load_q, load_v)
    if not load_valid:
        friction_jac = m.reference

    invalid[world, pair] = invalid[world, pair] or not valid or not load_valid
    # Runtime maps logical pitch/roll scales to A/B rotor coefficients.
    rotor_scale = wp.vec2(inertia_scale[world, m.vadr[0]], inertia_scale[world, m.vadr[1]])
    if pair == 2:
        rotor_scale = wp.vec2(rotor_scale[1], rotor_scale[0])
    inertia = wp.cw_mul(a.inertia, rotor_scale)
    extra = wp.transpose(jac)*wp.diag(inertia)*jac
    inertial = wp.transpose(jac)*wp.cw_mul(inertia, bias)
    logical_q = a.logical*load_q
    if not valid or not load_valid:
        logical_q = wp.vec2(0.)

    logical_v = a.logical*load_v
    resistance = wp.vec2(0.)
    b = wp.mat22(0.)
    for i in range(2):
        direction = int(0)
        if logical_v[i] < 0.:
            direction = 1

        axis_force, coefficient = nonlinear_friction(logical_v[i], a.axis_friction[i, direction], 0., 1., eps)
        resistance[i] = axis_force
        b[i, i] = coefficient

    x = logical_q[0]/.5
    y = logical_q[1]/.3
    c = a.posture
    gain = wp.exp(wp.log(2.)*wp.tanh(c[0]*x+c[1]*y+c[2]*x*x+c[3]*x*y+c[4]*y*y))
    for i in range(2):
        row = a.logical*wp.vec2(friction_jac[i, 0], friction_jac[i, 1])
        n = row/wp.length(row)
        u = wp.dot(n, logical_v)
        f = a.chain_a
        if i == 1:
            f = a.chain_b

        nonlinear, coefficient = nonlinear_friction(u, f[1], f[2], f[3], eps)
        resistance += gain*n*(f[0]*u+nonlinear)
        b += gain*(f[0]+coefficient)*wp.outer(n, n)

    # Independent joint draws with a symmetric positive-semidefinite dissipation
    # matrix. Row-only scaling breaks symmetry; congruence preserves passivity.
    diagonal = wp.diag(wp.vec2(wp.sqrt(scale[world, m.vadr[0]]),
                               wp.sqrt(scale[world, m.vadr[1]])))
    b = diagonal*wp.transpose(a.logical)*b*a.logical*diagonal
    resistance = b*load_v
    for i in range(2):
        force[world, m.vadr[i]] -= resistance[i]+inertial[i]
        force[world, a.gap_vadr[i]] -= resistance[i]
        for j in range(2):
            value = extra[i, j]
            if i == j:
                value -= 1.e-6

            add_matrix(mass, addresses, sparse, world, m.vadr[i], m.vadr[j], value)
            add_matrix(secant, addresses, sparse, world, m.vadr[i], m.vadr[j], b[i, j])
            add_matrix(secant, addresses, sparse, world, a.gap_vadr[i], a.gap_vadr[j], b[i, j])
            add_matrix(secant, addresses, sparse, world, a.gap_vadr[i], m.vadr[j], b[i, j])
            add_matrix(secant, addresses, sparse, world, m.vadr[i], a.gap_vadr[j], b[i, j])


@wp.kernel
def native_damping(drive_gap: wp.array[wp.vec2i], tendon_ids: wp.array[int],
                   damping: wp.array2d[float], dof_damping: wp.array2d[float],
                   addresses: wp.array2d[int], sparse: bool, secant: wp.array3d[float]):
    world, index = wp.tid()
    ids = drive_gap[index]
    b = damping[world % damping.shape[0], tendon_ids[index]]
    for i in range(2):
        add_matrix(secant, addresses, sparse, world, ids[i], ids[i],
                   dof_damping[world % dof_damping.shape[0], ids[i]])
        for j in range(2):
            add_matrix(secant, addresses, sparse, world, ids[i], ids[j], b)


@wp.kernel
def add_implicit_mass(dt: wp.array[float], secant: wp.array3d[float], mass: wp.array3d[float]):
    world, row, col = wp.tid()
    mass[world, row, col] += dt[world % dt.shape[0]]*secant[world, row, col]


@wp.kernel
def motor_pd(qadr: wp.array[int], vadr: wp.array[int], actuator: wp.array[int],
             gains: wp.array[wp.vec2], kp_scale: wp.array2d[float], kd_scale: wp.array2d[float],
             target: wp.array2d[float], qpos: wp.array2d[float], qvel: wp.array2d[float],
             invalid: wp.array2d[bool], curves: wp.array[wp.vec4], paired: wp.array[bool], ctrl: wp.array2d[float]):
    world, joint = wp.tid()
    damping = bool(False)
    for pair in range(4):
        damping = damping or invalid[world, pair]

    effort = gains[joint][0]*kp_scale[world, joint]*(target[world, joint]-qpos[world, qadr[joint]])
    effort -= gains[joint][1]*kd_scale[world, joint]*qvel[world, vadr[joint]]
    if damping:
        effort = -qvel[world, vadr[joint]]

    if not paired[joint]:
        limit = curve_limit(qvel[world, vadr[joint]], effort, curves[joint])
        effort = wp.clamp(effort, -limit, limit)

    ctrl[world, actuator[joint]] = effort


class RuntimePhysics:
    """Per-simulation physical callback and Runtime's constrained integration."""

    def __init__(self, sim, prefix='robot/'):
        from mujoco_warp._src import forward

        self.sim = sim
        sim.runtime_x1_physics = self
        self.implicit = False
        model, data = sim.wp_model, sim.wp_data
        device = sim.wp_device
        mjm = sim.mj_model
        ms, cs = mechanisms(mjm, prefix)
        q = wp.zeros((1, 4), dtype=wp.vec2, device=device)
        j = wp.zeros((1, 4), dtype=wp.mat22, device=device)
        v = wp.zeros_like(q)
        valid = wp.zeros((1, 4), dtype=bool, device=device)
        self.chains = wp.array([c for pair in cs for c in pair], dtype=Chain, device=device).reshape((4, 2))
        self.mechanisms = wp.array(ms, dtype=Mechanism, device=device)
        if not SERIAL:
            wp.launch(evaluate_geometry, dim=(1, 4), inputs=[self.mechanisms, self.chains, q, v, j, v, valid], device=device)
            if not valid.numpy().all():
                raise ValueError('Invalid Runtime reference Jacobian')

            for m, reference in zip(ms, j.numpy()[0], strict=True):
                m.reference = wp.mat22(*reference.flatten())

        self.mechanisms = wp.array(ms, dtype=Mechanism, device=device)
        self.invalid = wp.zeros((data.nworld, 4), dtype=bool, device=device)
        self.mass = data.M.reshape((data.nworld, 1, data.M.shape[1])) if data.M.ndim == 2 else data.M
        self.friction_scale = wp.ones((data.nworld, mjm.nv), dtype=float, device=device)
        self.inertia_scale = wp.ones((data.nworld, mjm.nv), dtype=float, device=device)
        self.secant = wp.zeros_like(self.mass)
        self.physical_mass = wp.zeros_like(data.M)
        addresses = np.full((mjm.nv, mjm.nv), -1, dtype=np.int32)
        rowadr, rownnz, colind = model.M_rowadr.numpy(), model.M_rownnz.numpy(), model.M_colind.numpy()
        for row in range(mjm.nv):
            for adr in range(rowadr[row], rowadr[row]+rownnz[row]):
                addresses[row, colind[adr]] = adr

        self.addresses = wp.array(addresses, dtype=int, device=device)
        groups = configuration()['dynamics_compensation']['joint_dynamics_parameters']
        self.eps = float(configuration()['dynamics_compensation']['friction_transition']['zero_velocity_rad_s'])
        direct = []
        for name, f in groups['direct_joint_friction'].items():
            a = Direct()
            a.drive = int(mjm.joint(prefix+name).dofadr[0])
            a.gap = int(mjm.joint(prefix+gap_name(name)).dofadr[0])
            a.coefficients = Vec5(*(float(f[k]) for k in ('coulomb_positive', 'coulomb_negative',
                                                        'stribeck_positive', 'stribeck_negative', 'stribeck_velocity')))
            direct.append(a)

        from .runtime_x1 import ALIGNED_DR, alignment_config
        if ALIGNED_DR:
            for name in alignment_config()['actuator_physics']['upper_armature_kg_m2']:
                a = Direct()
                a.drive = int(mjm.joint(prefix+name).dofadr[0])
                a.gap = int(mjm.joint(prefix+gap_name(name)).dofadr[0])
                a.coefficients = Vec5(.075, .075, 0., 0., 1.)
                direct.append(a)

        if SERIAL:
            for kind, friction in (
                ('left_ankle', groups['ankle_structure_friction']['left']),
                ('right_ankle', groups['ankle_structure_friction']['right']),
                ('waist', groups['waist_structure_friction']),
            ):
                for axis in ('pitch', 'roll'):
                    name = kind+'_'+axis
                    f = friction[axis]
                    a = Direct()
                    a.drive = int(mjm.joint(prefix+name).dofadr[0])
                    a.gap = int(mjm.joint(prefix+gap_name(name)).dofadr[0])
                    a.coefficients = Vec5(float(f['coulomb_positive']), float(f['coulomb_negative']), 0., 0., 1.)
                    direct.append(a)

        self.direct = wp.array(direct, dtype=Direct, device=device)
        physical = []
        for pair, key in enumerate(('left', 'right', 'waist')):
            m = ms[pair]
            if pair < 2:
                f = groups['ankle_structure_friction'][key]
                inertia = groups['ankle_rotor_inertia'][key]
                names = [key+'_ankle_pitch', key+'_ankle_roll']
            else:
                f = groups['waist_structure_friction']
                inertia = groups['waist_rotor_inertia']
                names = ['waist_roll', 'waist_pitch']

            p = ParallelPhysics()
            p.logical = wp.mat22(1., 0., 0., 1.) if pair < 2 else wp.mat22(0., 1., 1., 0.)
            gaps = [mjm.joint(prefix+gap_name(n)) for n in names]
            p.gap_qadr = wp.vec2i(*(int(g.qposadr[0]) for g in gaps))
            p.gap_vadr = wp.vec2i(*(int(g.dofadr[0]) for g in gaps))
            p.inertia = wp.vec2(*(float(inertia[k]) for k in ('motor_a_kg_m2', 'motor_b_kg_m2')))
            p.axis_friction = wp.mat22(*(float(f[axis][k]) for axis in ('pitch', 'roll')
                                        for k in ('coulomb_positive', 'coulomb_negative')))
            p.posture = Vec5(*f['posture_coefficients'])
            for chain in ('a', 'b'):
                setattr(p, 'chain_'+chain, wp.vec4(*(float(f['chains'][chain][k]) for k in
                        ('viscous', 'coulomb', 'stribeck_extra', 'stribeck_velocity'))))

            physical.append(p)

        self.physics = wp.array(physical, dtype=ParallelPhysics, device=device)
        joint_names = [mjm.joint(int(mjm.actuator_trnid[a, 0])).name for a in range(mjm.nu)]
        ids = [(int(mjm.joint(n).dofadr[0]), int(mjm.joint(gap_name(n)).dofadr[0])) for n in joint_names]
        self.drive_gap = wp.array(ids, dtype=wp.vec2i, device=device)
        self.tendon_ids = wp.array([mjm.tendon(load_name(n)).id for n in joint_names], dtype=int, device=device)
        if model.callback.passive is not None:
            raise ValueError('Runtime physics requires sole ownership of passive callback')

        model.callback.passive = self
        original_create_graph = sim.create_graph

        def create_graph():
            self.implicit = False
            original_create_graph()
            if sim.use_cuda_graph:
                # The native step graph is replaced below, never executed.
                # Release its collision workspace before capturing our step.
                sim.step_graph = None
                with wp.ScopedDevice(device), wp.ScopedCapture() as capture:
                    self.step()

                sim.step_graph = capture.graph

        def step():
            with wp.ScopedDevice(device), sim.nan_guard.watch(sim.data):
                if sim.use_cuda_graph:
                    wp.capture_launch(sim.step_graph)
                else:
                    self.step()

        sim.create_graph = create_graph
        sim.step = step
        sim.create_graph()
        sim.expand_model_fields(('dof_invweight0', 'body_invweight0', 'tendon_invweight0'))
        original_recompute = sim.recompute_constants

        def recompute_constants(level):
            original_recompute(level)
            self.reference_weights()

        sim.recompute_constants = recompute_constants
        self.reference_weights()

    def __call__(self, model, data):
        self.secant.zero_()
        wp.launch(direct_physics, dim=(data.nworld, self.direct.size), inputs=[self.direct, self.eps,
                  data.qvel, data.qfrc_passive, self.friction_scale, self.addresses, model.is_sparse, self.secant], device=data.qpos.device)
        if not SERIAL:
            wp.launch(parallel_physics, dim=(data.nworld, 3), inputs=[self.mechanisms, self.chains,
                      self.physics, self.eps, data.qpos, data.qvel, data.qfrc_passive, self.mass,
                      self.addresses, model.is_sparse, self.secant, self.invalid, self.friction_scale, self.inertia_scale], device=data.qpos.device)
        if self.implicit:
            wp.copy(self.physical_mass, data.M)
            wp.launch(native_damping, dim=(data.nworld, self.drive_gap.size), inputs=[self.drive_gap,
                      self.tendon_ids, model.tendon_damping, model.dof_damping, self.addresses,
                      model.is_sparse, self.secant], device=data.qpos.device)
            wp.launch(add_implicit_mass, dim=self.mass.shape, inputs=[model.opt.timestep, self.secant, self.mass],
                      device=data.qpos.device)

    def step(self):
        from mujoco_warp._src import forward, smooth

        model, data = self.sim.wp_model, self.sim.wp_data
        self.implicit = True
        forward.forward(model, data)
        wp.copy(data.M, self.physical_mass)
        smooth.factor_m(model, data)
        forward._advance(model, data, data.qacc)
        self.implicit = False

    def install_control(self, names, gains, kp_scale, kd_scale):
        import torch

        model = self.sim.mj_model
        device = self.sim.wp_device
        self.target = torch.zeros((self.sim.num_envs, len(names)), device=str(device))
        self.target_wp = wp.from_torch(self.target)
        self.kp_scale = wp.from_torch(kp_scale)
        self.kd_scale = wp.from_torch(kd_scale)
        joints = [model.joint('robot/'+name) for name in names]
        self.qadr = wp.array([int(j.qposadr[0]) for j in joints], dtype=int, device=device)
        self.vadr = wp.array([int(j.dofadr[0]) for j in joints], dtype=int, device=device)
        self.actuator_ids = wp.array([int(np.flatnonzero(model.actuator_trnid[:, 0] == j.id)[0])
                                     for j in joints], dtype=int, device=device)
        self.gains = wp.array(gains, dtype=wp.vec2, device=device)
        self.curves = wp.array([joint_curve(n) for n in names], dtype=wp.vec4, device=device)
        self.paired = wp.array([
            not SERIAL and ('_ankle_' in n or n in ('waist_roll', 'waist_pitch', 'neck_roll', 'neck_pitch'))
            for n in names], dtype=bool, device=device)
        if self.sim.wp_model.callback.control is not None:
            raise ValueError('Runtime PD cannot be combined with another control limiter')

        self.sim.wp_model.callback.control = self.control
        self.sim.create_graph()

    def control(self, model, data):
        wp.launch(motor_pd, dim=self.target.shape, inputs=[self.qadr, self.vadr, self.actuator_ids,
                  self.gains, self.kp_scale, self.kd_scale, self.target_wp, data.qpos, data.qvel,
                  self.invalid, self.curves, self.paired, data.ctrl], device=data.qpos.device)
        if not SERIAL:
            wp.launch(limit_pairs, dim=(data.nworld, 4), inputs=[self.mechanisms, self.chains,
                      data.qpos, data.qvel, data.ctrl, self.invalid], device=data.qpos.device)

    def reference_weights(self):
        """MuJoCo Warp qpos0 inverse weights, including Runtime coupled rotors.

        Uses the installed io.set_const_0 kernels, whose normal path omits
        custom passive callbacks when assembling the reference mass matrix.
        """
        from mujoco_warp._src import io, smooth

        m, d = self.sim.wp_model, self.sim.wp_data
        with wp.ScopedDevice(self.sim.wp_device):
            saved = wp.clone(d.qpos)
            wp.launch(io._copy_qpos0_to_qpos, dim=(d.nworld, m.nq), inputs=[m.qpos0], outputs=[d.qpos])
            smooth.kinematics(m, d)
            smooth.com_pos(m, d)
            smooth.tendon(m, d)
            smooth.crb(m, d)
            smooth.tendon_armature(m, d)
            self.implicit = False
            self(m, d)
            smooth.factor_m(m, d)
            # dof_invweight0: computed per joint with averaging for multi-DOF joints
            # FREE: 6 DOFs, trans gets mean(A[0:3]), rot gets mean(A[3:6])
            # BALL: 3 DOFs, all get mean(A[0:3])
            # HINGE/SLIDE: 1 DOF, gets A[0,0]
            if m.nv > 0:
              unit_vec = wp.zeros((d.nworld, m.nv), dtype=float)
              result_vec = wp.zeros((d.nworld, m.nv), dtype=float)
              dof_A_diag = wp.zeros((d.nworld, m.nv), dtype=float)
          
              # TODO(team): more efficient approach instead of looping over nv?
              for dofid in range(m.nv):
                wp.launch(io._set_unit_vector, dim=d.nworld, inputs=[dofid], outputs=[unit_vec])
                smooth.solve_m(m, d, result_vec, unit_vec)
                wp.launch(io._extract_dof_A_diag, dim=d.nworld, inputs=[dofid, result_vec], outputs=[dof_A_diag])
          
              wp.launch(
                io._finalize_dof_invweight0,
                dim=(d.nworld, m.nv),
                inputs=[m.dof_jntid, m.jnt_type, m.jnt_dofadr, dof_A_diag],
                outputs=[m.dof_invweight0],
              )
          
            # body_invweight0: computed as mean diagonal of J * inv(M) * J'
            # where J is the 6xnv body Jacobian (3 rows translation, 3 rows rotation)
            if m.nv > 0:
              body_jac_row = wp.zeros((d.nworld, m.nv), dtype=float)
              body_result_vec = wp.zeros((d.nworld, m.nv), dtype=float)
              body_A_diag = wp.zeros((d.nworld, m.nbody, 6), dtype=float)
          
              # TODO(team): more efficient approach instead of nested iterations?
              for bodyid in range(1, m.nbody):
                for row_idx in range(6):
                  wp.launch(
                    io._compute_body_jac_row,
                    dim=d.nworld,
                    inputs=[
                      m.nv,
                      bodyid,
                      row_idx,
                      m.body_parentid,
                      m.body_rootid,
                      m.body_dofadr,
                      m.body_dofnum,
                      m.dof_parentid,
                      d.subtree_com,
                      d.xipos,
                      d.cdof,
                    ],
                    outputs=[body_jac_row],
                  )
                  smooth.solve_m(m, d, body_result_vec, body_jac_row)
                  wp.launch(
                    io._compute_body_A_diag_entry,
                    dim=d.nworld,
                    inputs=[m.nv, bodyid, row_idx, body_jac_row, body_result_vec],
                    outputs=[body_A_diag],
                  )
          
              wp.launch(
                io._finalize_body_invweight0,
                dim=(d.nworld, m.nbody),
                inputs=[m.body_weldid, body_A_diag],
                outputs=[m.body_invweight0],
              )
            else:
              m.body_invweight0.zero_()
          
            # tendon_invweight0[t] = J_t * inv(M) * J_t'
            if m.ntendon > 0:
              ten_J_vec = wp.empty((d.nworld, m.nv), dtype=float)
              ten_result_vec = wp.empty((d.nworld, m.nv), dtype=float)
          
              for tenid in range(m.ntendon):
                ten_J_vec.zero_()
                wp.launch(
                  io._copy_tendon_jacobian,
                  dim=d.nworld,
                  inputs=[tenid, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.ten_J],
                  outputs=[ten_J_vec],
                )
                smooth.solve_m(m, d, ten_result_vec, ten_J_vec)
                wp.launch(
                  io._compute_tendon_dot_product,
                  dim=d.nworld,
                  inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, tenid, d.ten_J, ten_result_vec],
                  outputs=[m.tendon_invweight0],
                )
          
            wp.copy(d.qpos, saved)
            self.sim.forward()
