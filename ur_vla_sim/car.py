"""One car per world as a Warp kernel: suspension, tyres, motor and steering servo (physics step 2 ms).

Servo delay, lag and rate limit on the wheel angle; VESC speed control -> thrust; four suspension rays with preload, bump
stop and a series tyre spring; combined-slip Pacejka tyres; a bristle model that holds the car still; aerodynamic drag.
Tyre, motor and servo numbers come from ur-mujoco (identified on UNICORN's car), body and suspension from slash.yaml.
"""

import math
from pathlib import Path

import numpy as np
import warp as wp
import yaml
from ur_mujoco.vehicle import SingleTrackModel

SPEC = {k: v["value"] for k, v in yaml.safe_load((Path(__file__).parent / "slash.yaml").read_text()).items()}
CM = SingleTrackModel(condition="normal", internal_dt=0.01)
_D = CM.d
DT = 0.002  # [s] physics step
SUBSTEPS = 25  # per control step of 50 ms
_GRAVITY = 9.81

COM = np.array(SPEC["com"], float)  # in the spec frame: floor under the rear axle, x forward, z up
WHEEL_RADIUS = float(SPEC["wheel_radius"])
MAX_STEER = math.radians(float(SPEC["max_wheel_angle_deg"]))
WHEELBASE = float(SPEC["wheel_centers"]["fl"][0])
HUBS = np.array([SPEC["wheel_centers"][n] for n in ("fl", "fr", "rl", "rr")], float) - COM  # rest pose, body frame
_mass = float(SPEC["mass"])
_front = COM[0] / WHEELBASE  # share of the weight on the front axle
_fz0 = _mass * _GRAVITY * np.array([_front, _front, 1 - _front, 1 - _front]) / 2
_droop = np.array([SPEC[f"travel_droop_{a}"] for a in ("front", "front", "rear", "rear")], float)
_hub_low = HUBS - np.c_[np.zeros(4), np.zeros(4), _droop]
_hold_v, _bristle_k, _bristle_c, _brake = (float(SPEC[k]) for k in ("hold_v", "bristle_k", "bristle_c", "hold_brake_force"))

NB = 64  # length of the delay buffers
KD_S = wp.constant(min(int(round(CM.tau_d / DT)), NB - 1))
KD_C = wp.constant(min(int(round(_D["delay"] / DT)), NB - 1))
LAG = wp.constant(1.0 - math.exp(-DT / CM.tau_s))
RATE = wp.constant(float(CM.s_rate * CM.sg * DT) if CM.s_rate is not None else 1e9)
H = wp.constant(DT); MASS = wp.constant(_mass); RW = wp.constant(WHEEL_RADIUS); KERPM = wp.constant(CM.kerpm); KR = wp.constant(CM.kr)
DMAX = wp.constant(MAX_STEER); CDRAG = wp.constant(CM.cd); VEPS = wp.constant(CM.v_eps); KX = wp.constant(CM.kx)
MW = wp.constant(_D["wheel_inertia_over_m"] * _mass * CM.kr ** 2 / 4.0)
FC = wp.constant(_D["friction_coulomb_over_m"]); FV = wp.constant(_D["friction_viscous_over_m"])
RAMP = wp.constant(_D["ramp_erpm_per_s"]); KP = wp.constant(_D["kp"]); KI = wp.constant(_D["ki"])
PLD = wp.constant(_D["p_limit_drive"]); PLB = wp.constant(_D["p_limit_brake"]); IMAX = wp.constant(_D["i_max"])
IREG = wp.constant(_D["i_regen_battery"]); MINE = wp.constant(_D["min_erpm"]); KPOFF = wp.constant(_D["kp_off"])
PLOFF = wp.constant(_D["p_limit_off"]); TPA = wp.constant(_D["thrust_per_amp_over_m"]); BGR = wp.constant(_D["brake_gain_ratio"])
DVE = wp.constant(_D["duty_V_per_erpm"]); DVA = wp.constant(_D["duty_V_per_A"]); VNOM = wp.constant(_D["v_nominal"])
HOLDV = wp.constant(_hold_v); KB = wp.constant(_bristle_k); CB = wp.constant(_bristle_c); FBR = wp.constant(_brake)
BF, CF, DF, EF = (wp.constant(float(x)) for x in (CM.Bf, CM.Cf, CM.Df, CM.Ef))
BR, CR, DR, ER = (wp.constant(float(x)) for x in (CM.Br, CM.Cr, CM.Dr, CM.Er))
OFF = wp.constant(0.12)
HUB = wp.constant(wp.mat44(*np.c_[_hub_low, np.zeros(4)].ravel().tolist()))      # rows: hub (body frame, full droop)
DROOP4 = wp.constant(wp.vec4(*_droop))
FZ04 = wp.constant(wp.vec4(*_fz0))

# suspension row of one car, in the order the kernel reads it
SUSPENSION = ["k_front", "k_rear", "c_front", "c_rear", "sag_front", "sag_rear", "bump_front", "bump_rear", "bump_k",
              "bump_c_compress", "bump_c_rebound", "chassis_on", "chassis_k", "chassis_c_compress", "chassis_c_rebound",
              "chassis_mu", "chassis_clearance", "chassis_half_length", "chassis_half_width", "tire_on", "tire_k", "tire_c"]  # fmt: skip


def suspension_row():
    p = SPEC["suspension"]
    chassis_z = float(np.mean(_hub_low[:, 2]) + np.mean(_droop)) - WHEEL_RADIUS + p["chassis_clearance"]
    return [float(p[k]) for k in SUSPENSION] + [float(np.mean(_hub_low[:, 0])), chassis_z, 1.0]  # last: tyre friction scale


@wp.func
def susp_f(xs: float, vs: float, fz0: float, k: float, c: float, sag: float, bmp: float, kb: float, cbc: float, cbr: float):
    """Suspension force at compression xs (from full droop) and rate vs: preload so that xs = sag carries fz0, linear spring,
    damper, bump stop k x + c v past sag + bmp that never pulls."""
    f = (fz0 + k * (xs - sag)) * wp.min(1.0, wp.max(xs, 0.0) / 0.002) + c * vs
    if xs > sag + bmp:
        cb = cbc
        if vs < 0.0:
            cb = cbr
        f += wp.max(kb * (xs - sag - bmp) + cb * vs, 0.0)
    return f


@wp.func
def hub_b(i: int):
    return wp.vec3(HUB[i, 0], HUB[i, 1], HUB[i, 2])


@wp.func
def mf(s: float, B: float, C: float, D: float, E: float):
    bs = B * s
    return D * wp.sin(C * wp.atan(bs - E * (bs - wp.atan(bs))))


@wp.func
def sgnf(x: float):
    if x > 0.0:
        return 1.0
    if x < 0.0:
        return -1.0
    return 0.0


@wp.kernel
def ray_org(xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33], b: int, org: wp.array2d[wp.vec3], dirn: wp.array2d[wp.vec3],
            prm: wp.array2d[float]):
    w, i = wp.tid()
    R = xmat[w, b]
    zb = wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    sag = prm[w, 4]
    if i >= 2:
        sag = prm[w, 5]
    org[w, i] = xpos[w, b] + R * (hub_b(i) - wp.vec3(0.0, 0.0, sag - DROOP4[i])) + zb * OFF
    dirn[w, i] = -zb


@wp.kernel
def car_step(xpos: wp.array2d[wp.vec3], xmat: wp.array2d[wp.mat33], qvel: wp.array2d[float], b: int,
             dist: wp.array2d[float], nrm: wp.array2d[wp.vec3],
             cmd_v: wp.array[float], cmd_d: wp.array[float], k: wp.array[int],
             dbuf: wp.array2d[float], cbuf: wp.array2d[float], df: wp.array[float], sp: wp.array[float], integ: wp.array[float],
             vw: wp.array2d[float], spin: wp.array2d[float], e: wp.array3d[float],
             heave: wp.array2d[float], fz_out: wp.array2d[float], fsum: wp.array[wp.vec3],
             xfrc: wp.array2d[wp.spatial_vector], prm: wp.array2d[float], tx: wp.array2d[float],
             pk: wp.array2d[float]):
    w = wp.tid()
    t = k[w]
    cmd_erpm = cmd_v[w] * KERPM
    dcmd = wp.clamp(cmd_d[w], -DMAX, DMAX)
    # servo: delay, lag, rate limit (deque append then [-1-kd] == ring write t, read t-kd)
    dbuf[w, t % NB] = dcmd
    cbuf[w, t % NB] = cmd_erpm
    u = dbuf[w, (t - KD_S + NB) % NB]
    dd = LAG * (u - df[w])
    dd = wp.clamp(dd, -RATE, RATE)
    dl = df[w] + dd
    df[w] = dl
    k[w] = t + 1
    # VESC PID (SingleTrackModel._pid)
    vwm = 0.25 * (vw[w, 0] + vw[w, 1] + vw[w, 2] + vw[w, 3])
    erpm = vwm * KERPM
    c = cbuf[w, (t - KD_C + NB) % NB]
    s0 = sp[w]
    s1 = s0 + wp.clamp(c - s0, -RAMP * H, RAMP * H)
    er = s1 - erpm
    sg = sgnf(erpm + 0.1 * s1 + 1e-9)
    p_raw = sg * KP * er
    sat = (p_raw > PLD) or (p_raw < -PLB)
    pm = wp.clamp(p_raw, -PLB, PLD)
    on = wp.abs(s1) >= MINE
    ig = integ[w]
    i_new = wp.clamp(ig + KI * er * H, -IMAX, IMAX)
    if on:
        if not sat:
            ig = i_new
    else:
        ig = 0.0
    om = pm + sg * ig
    duty = wp.max(wp.abs(DVE * erpm + DVA * sg * om) / VNOM, 0.02)
    om = wp.min(wp.max(om, -IREG / duty), IMAX)
    if not on:
        om = wp.clamp(sg * KPOFF * er, -PLOFF, PLD)
    cur = sg * om
    sp[w] = s1; integ[w] = ig
    bg = float(1.0)
    if cur * vwm < 0.0:
        bg = BGR
    thrust = cur * TPA * KR * bg * MASS
    fric = (FC * wp.tanh(vwm / 0.05) + FV * vwm) * KR * MASS
    # body state (xpos/xmat from the last forward pass)
    pos = xpos[w, b]; R = xmat[w, b]
    vel = wp.vec3(qvel[w, 0], qvel[w, 1], qvel[w, 2])
    omg = R * wp.vec3(qvel[w, 3], qvel[w, 4], qvel[w, 5])
    xb0 = wp.vec3(R[0, 0], R[1, 0], R[2, 0]); yb0 = wp.vec3(R[0, 1], R[1, 1], R[2, 1]); zb = wp.vec3(R[0, 2], R[1, 2], R[2, 2])
    ray = -zb
    F = wp.vec3(0.0); Tq = wp.vec3(0.0)
    holding = wp.abs(cmd_erpm) < 1e-6
    f0l = wp.vec4(FZ04[0], FZ04[1], FZ04[2], FZ04[3])   # local copy: Warp 1.17 read the constant as 0 inside the bristle branch (-> NaN)
    gp = wp.vec3(0.0); gn = wp.vec3(0.0); ng = float(0.0)
    for i in range(4):
        ax = 0                                         # parameter column offset: front 0, rear 1
        if i >= 2:
            ax = 1
        sag = prm[w, 4 + ax]; bmp = prm[w, 6 + ax]
        hub = pos + R * (hub_b(i) - wp.vec3(0.0, 0.0, sag - DROOP4[i]))
        dro = sag
        dr = dist[w, i]
        if dr >= 0.0:
            dr = dr - OFF
        n = nrm[w, i]
        if dist[w, i] >= 0.0 and wp.length(n) > 0.5:
            gp += hub + ray * dr; gn += n; ng += 1.0
        fx = float(0.0)
        hv = -dro
        fzv = float(0.0)
        if dr < -OFF or dr > RW or dr < -1.0 or wp.dot(n, ray) > -0.05:
            e[w, i, 0] = 0.0; e[w, i, 1] = 0.0
            tx[w, i] = 0.0
        else:
            comp = RW - dr
            p = hub + ray * dr
            if wp.length(n) < 0.5 or wp.dot(n, zb) < 0.3:
                n = wp.vec3(0.0, 0.0, 1.0)
            comp_v = wp.dot(vel + wp.cross(omg, hub - pos), ray)
            fz = float(0.0)
            xs = comp
            if prm[w, 19] > 0.5:                       # tyre spring + damper in series (massless): solve F_tyre(x_t) = F_susp(comp - x_t)
                lo = float(0.0)
                hi = comp
                xt = float(0.0)
                for it in range(18):
                    xt = 0.5 * (lo + hi)
                    vtt = (xt - tx[w, i]) / H
                    ftt = prm[w, 20] * xt + prm[w, 21] * vtt
                    fsm = wp.min(wp.max(susp_f(comp - xt, comp_v - vtt, f0l[i], prm[w, ax], prm[w, 2 + ax], sag, bmp, prm[w, 8], prm[w, 9], prm[w, 10]), 0.0), 1500.0)
                    if ftt < fsm:
                        lo = xt
                    else:
                        hi = xt
                vtt = (xt - tx[w, i]) / H
                xs = comp - xt
                fz = wp.min(wp.max(susp_f(xs, comp_v - vtt, f0l[i], prm[w, ax], prm[w, 2 + ax], sag, bmp, prm[w, 8], prm[w, 9], prm[w, 10]), 0.0), 1500.0)
                tx[w, i] = xt
            else:
                tx[w, i] = 0.0
                fz = wp.min(wp.max(susp_f(comp, comp_v, f0l[i], prm[w, ax], prm[w, 2 + ax], sag, bmp, prm[w, 8], prm[w, 9], prm[w, 10]), 0.0), 1500.0)
            hv = xs - dro
            fzv = fz
            pk[w, 0] = wp.max(pk[w, 0], fz); pk[w, 1] = wp.max(pk[w, 1], xs)      # peaks, for diagnosis
            rv = vel + wp.cross(omg, p - pos)
            a = float(0.0)
            B = float(BR); C = float(CR); Dd = float(DR); E = float(ER)
            if i < 2:
                a = dl
                B = BF; C = CF; Dd = DF; E = EF
            xb = xb0 * wp.cos(a) + yb0 * wp.sin(a)
            f = wp.normalize(xb - wp.dot(xb, n) * n)
            l = wp.cross(n, f)
            vlong = wp.dot(rv, f); vlat = wp.dot(rv, l)
            vwi = vw[w, i]
            vn = wp.sqrt(wp.max(vwi * vwi, vlong * vlong) + VEPS * VEPS)
            sx = KX * (vwi - vlong) / vn
            sy = -vlat / vn
            sm = wp.sqrt(sx * sx + sy * sy + 1e-10)
            mu = mf(sm, B, C, Dd, E) * prm[w, 24]            # tyre friction scale (1 = sysid)
            fx = fz * mu * sx / sm
            fy = fz * mu * sy / sm
            # bristle anchor (hold="bristle")
            V = wp.sqrt(wp.max(vwi * vwi, vlong * vlong) + vlat * vlat)
            wh = wp.max(0.0, 1.0 - V / HOLDV)
            if wh > 0.0:
                vs0 = vlong - vwi; vs1 = vlat
                e0 = e[w, i, 0] + vs0 * H; e1 = e[w, i, 1] + vs1 * H
                sc = fz / f0l[i]
                fb0 = -KB * sc * e0; fb1 = -KB * sc * e1
                cap = Dd * fz
                nb = wp.sqrt(fb0 * fb0 + fb1 * fb1)
                if nb > cap:
                    r = cap / nb
                    e0 = e0 * r; e1 = e1 * r; fb0 = fb0 * r; fb1 = fb1 * r
                e[w, i, 0] = e0; e[w, i, 1] = e1
                fb0 = fb0 - CB * sc * vs0; fb1 = fb1 - CB * sc * vs1
                nb = wp.sqrt(fb0 * fb0 + fb1 * fb1)
                if nb > cap:
                    r = cap / nb
                    fb0 = fb0 * r; fb1 = fb1 * r
                fx = wh * fb0 + (1.0 - wh) * fx; fy = wh * fb1 + (1.0 - wh) * fy
            else:
                e[w, i, 0] = 0.0; e[w, i, 1] = 0.0
            Fw = fz * n + fx * f + fy * l
            F += Fw; Tq += wp.cross(p - pos, Fw)
        vnew = vw[w, i] + H * (thrust / 4.0 - fx - fric / 4.0) / MW
        if holding and wp.abs(vw[w, i]) < HOLDV:
            hb = H * FBR / MW
            if wp.abs(vnew) <= hb:
                vnew = 0.0
            else:
                vnew = vnew - sgnf(vnew) * hb
        vw[w, i] = vnew
        spin[w, i] = spin[w, i] + vnew * H / RW
        heave[w, i] = hv; fz_out[w, i] = fzv
    if prm[w, 11] > 0.5 and ng > 0.0:                  # chassis bottom: 4 points, inelastic contact with the plane of the wheel hits
        gp = gp / ng; gn = wp.normalize(gn)
        for j in range(4):
            sx = float(1.0)
            sy = float(1.0)
            if j >= 2:
                sx = -1.0
            if j % 2 == 1:
                sy = -1.0
            cp = pos + R * wp.vec3(prm[w, 22] + sx * prm[w, 17], sy * prm[w, 18], prm[w, 23])
            pen = wp.dot(gp - cp, gn)
            if pen > 0.0 and pen < 0.15:
                vr = vel + wp.cross(omg, cp - pos)
                vn = -wp.dot(vr, gn)                   # > 0: moving into the ground
                cc = prm[w, 13]
                if vn < 0.0:
                    cc = prm[w, 14]
                fn = wp.max(prm[w, 12] * pen + cc * vn, 0.0)
                vt = vr + vn * gn
                ft = -prm[w, 15] * fn * vt / (wp.length(vt) + 0.05)
                Fc = fn * gn + ft
                F += Fc; Tq += wp.cross(cp - pos, Fc)
    pk[w, 2] = wp.max(pk[w, 2], wp.sqrt(qvel[w, 3] * qvel[w, 3] + qvel[w, 4] * qvel[w, 4]))   # roll/pitch rate (body)
    vlg = wp.dot(vel, xb0)
    F += -xb0 * CDRAG * MASS * vlg * wp.abs(vlg)
    fsum[w] = F
    xfrc[w, b] = wp.spatial_vector(F, Tq)
