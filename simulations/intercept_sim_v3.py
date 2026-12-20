"""
Throwable intercept drone, sim v3: guidance work on top of the v2 IMU navigation model.

Always uses IMU navigation (strapdown INS, no aiding) and the relative-state target filter.
Scenarios (throw, target, IMU errors) are identical to v1/v2 for the same seed. Camera noise
now has its own random stream so guidance changes do not reshuffle sensor noise.

New in v3
  1. Terminal speed schedule: commanded speed ramps from V_DES down to V_TERM as estimated range
     goes from R_S1 to R_S0, so contact speed is a design parameter, not an accident.
  2. Hybrid guidance: predicted-intercept-point (PIP) until estimated range < R_HAND, then PN.
     R_HAND = 0 is pure PIP, R_HAND = 1e9 is pure PN.
  3. Re-attack: a pass ends when range was inside R_ARM and then grows D_PASS above its minimum.
     The drone then runs a turn-around mode (PIP at V_RE) until closing speed is positive again.
  4. Altitude floor: height estimate = INS vertical channel corrected by a downward ToF
     (0.03 m noise, 4 m range, only valid below 60 deg tilt). While the target is farther than
     R_FLOOR_OFF the guidance adds a vertical acceleration that keeps height above Z_FLOOR.
  Ground contact is a bounce (restitution 0.3) and is counted; crash = ground impact above V_SOFT.
  Pass accounting: a run that never gets within R_ARM before T_PASS1 is a lost-target miss and
  does not earn a second pass. Only a genuine flyby miss does.

Usage: python3 intercept_sim_v3.py <tune|hyb|final_pip|final_hyb> [n] ['{"param": value}']
"""
import os
import sys
import time
import json
import numpy as np
from multiprocessing import Pool

import intercept_sim as v1
from intercept_sim import (G, M, T_MAX, A_MIX, A_INV, ZB, DT, R_HIT, CD, RHO, A_REF, CAM_HZ,
                           SIG_B, SIG_R, SIG_A, A_MAX, so3_exp, t_intercept, attitude_control, IB)
from intercept_sim_v2 import (GRAV, GYRO_RANGE, ACC_RANGE, SIG_GN, SIG_GB, SIG_AN, SIG_AB,
                              SIG_ATT0, SIG_V0)

V_SOFT = 12.0
Z_FLOOR, R_FLOOR_OFF, K_FZ, K_FD = 0.8, 2.0, 15.0, 6.0
TOF_MAX, SIG_TOF = 4.0, 0.03
DEFAULTS = dict(K_V=3.0, V_DES=16.0, V_TERM=16.0, R_S1=8.0, R_S0=1.5, R_HAND=0.0, V_RE=12.0,
                reattack=False, n_pass_max=2, floor=True, N_PN=4.0, K_SP=1.5, fov_deg=50.0,
                spin_max=12.0, nav="imu", V_REL=None, dodge=False, R_DODGE=6.0, A_DODGE=6.0, SWING_DEG=40.0, LEG=0.7, R_ARM=4.0, D_PASS=0.7, T_PASS1=5.0, T_END=10.0)


def set_vehicle(mass, arm, tw, cage_d, wn=25.0):
    """Rescale mass, inertia (scaled from the 80 g / 30 mm baseline), thrust, cage drag area and gains."""
    global M, IB, T_MAX, A_MIX, A_INV, A_REF
    f = (mass / 0.08) * (arm / 0.03) ** 2
    ixx, izz = 5e-5 * f, 8e-5 * f
    M, IB, T_MAX, A_REF = mass, np.diag([ixx, ixx, izz]), tw * mass * G / 4.0, np.pi * (cage_d / 2) ** 2
    xs, ys = np.array([arm, -arm, -arm, arm]), np.array([arm, arm, -arm, -arm])
    A_MIX = np.vstack([np.ones(4), ys, -xs, np.array([1.0, -1.0, 1.0, -1.0]) * v1.KM])
    A_INV = np.linalg.inv(A_MIX)
    v1.M, v1.IB, v1.T_MAX = M, IB, T_MAX
    v1.KR = np.diag([ixx * wn ** 2, ixx * wn ** 2, izz * wn ** 2])
    v1.KW = np.diag([1.6 * wn * ixx, 1.6 * wn * ixx, 1.6 * wn * izz])


def simulate3(seed, v_t, prm):
    c = dict(DEFAULTS)
    c.update(prm)
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 10_000)
    rng3 = np.random.default_rng(seed + 20_000)
    fov = np.radians(c["fov_deg"])

    rho, az = rng.uniform(12, 22), np.radians(rng.uniform(-25, 25))
    pt0 = np.array([rho * np.cos(az), rho * np.sin(az), 0.12])
    hd = np.arctan2(-pt0[1], -pt0[0]) + np.radians(rng.uniform(-70, 70))
    vdir = np.array([np.cos(hd), np.sin(hd), 0.0])
    p = np.array([0.0, 0.0, 1.8])
    az_t, el = az + np.radians(rng.normal(0, 6)), np.radians(rng.uniform(25, 55))
    v = rng.uniform(14, 22) * np.array([np.cos(el) * np.cos(az_t), np.cos(el) * np.sin(az_t), np.sin(el)])
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    R = so3_exp(ax * np.radians(rng.uniform(0, 90))) @ so3_exp(np.array([0, 0, rng.uniform(0, 2 * np.pi)]))
    w = rng.normal(size=3)
    w *= rng.uniform(0, c["spin_max"]) / np.linalg.norm(w)
    t_on, rbias = rng.uniform(0.10, 0.25), rng.normal(0, 0.03)

    gb, ab = rng2.normal(0, SIG_GB, 3), rng2.normal(0, SIG_AB, 3)
    Rh = R @ so3_exp(rng2.normal(0, SIG_ATT0, 3))
    vh = v + rng2.normal(0, SIG_V0, 3)
    zh = p[2] + rng2.normal(0, 0.1)
    wm = np.clip(w + gb, -GYRO_RANGE, GYRO_RANGE)
    if c["nav"] == "truth":
        Rh, vh, zh, wm = R.copy(), v.copy(), p[2], w.copy()
    a_acc = np.zeros(3)

    every = int(round(1.0 / CAM_HZ / DT))
    dtk = every * DT
    Fk = np.eye(6)
    Fk[:3, 3:] = dtk * np.eye(3)
    Qk = SIG_A ** 2 * np.block([[dtk ** 4 / 4 * np.eye(3), dtk ** 3 / 2 * np.eye(3)],
                                [dtk ** 3 / 2 * np.eye(3), dtk ** 2 * np.eye(3)]])
    xk, P, init = np.zeros(6), np.eye(6), False
    Ta = np.zeros(4)
    phase, rmin, armed, npass = "mid", np.inf, False, 1
    hit, hit_pass, rel, crash, best, t = False, 0, np.nan, False, 1e9, 0.0
    seen, tot, bounces = 0, 0, 0

    ptv, vtv = pt0.copy(), vdir * v_t
    psi0 = psi = np.arctan2(vdir[1], vdir[0])
    dodging, t_dodge, sgn = False, 0.0, 1.0

    for k in range(int(c["T_END"] / DT)):
        t = k * DT
        if c["dodge"] and v_t > 0:
            if (not dodging) and np.linalg.norm(ptv - p) < c["R_DODGE"]:
                dodging, t_dodge = True, t
                nl = np.array([-np.sin(psi), np.cos(psi), 0.0])
                sgn = -1.0 if nl @ (p - ptv) > 0 else 1.0
            if dodging:
                leg = int((t - t_dodge) / c["LEG"])
                psi_cmd = psi0 + sgn * np.radians(c["SWING_DEG"]) * (-1.0) ** leg
                lim = c["A_DODGE"] / v_t * DT
                psi += float(np.clip(psi_cmd - psi, -lim, lim))
                vtv = v_t * np.array([np.cos(psi), np.sin(psi), 0.0])

        if k % every == 0:
            if init:
                a_bar = a_acc / every
                xk[:3] = xk[:3] + xk[3:] * dtk - 0.5 * a_bar * dtk ** 2
                xk[3:] = xk[3:] - a_bar * dtk
                P = Fk @ P @ Fk.T + Qk
            a_acc = np.zeros(3)
            r = ptv - p
            rn = np.linalg.norm(r)
            u = r / rn
            tot += 1
            if np.arccos(np.clip(u @ R[:, 0], -1, 1)) < fov:
                seen += 1
                ub = R.T @ u
                n = rng3.normal(size=3)
                n -= ub * (n @ ub)
                ubm = ub + SIG_B * n
                ubm /= np.linalg.norm(ubm)
                um = Rh @ ubm
                z = rn * (1 + rbias + SIG_R * rng3.normal()) * um
                uu = np.outer(um, um)
                Rm = (SIG_R * rn) ** 2 * uu + (rn * SIG_B) ** 2 * (np.eye(3) - uu) + 1e-4 * np.eye(3)
                if not init:
                    xk = np.concatenate([z, -vh])
                    P = np.zeros((6, 6))
                    P[:3, :3], P[3:, 3:] = Rm, 100 * np.eye(3)
                    init = True
                else:
                    K = P[:, :3] @ np.linalg.inv(P[:3, :3] + Rm)
                    xk = xk + K @ (z - xk[:3])
                    P = P - K @ P[:3, :]
            if R[2, 2] > 0.5 and p[2] / R[2, 2] < TOF_MAX:       # downward ToF, valid reading
                h_meas = (p[2] / R[2, 2] + SIG_TOF * rng3.normal()) * max(Rh[2, 2], 0.3)
                zh += 0.3 * (h_meas - zh)

        a, los, rr = np.zeros(3), np.array([vh[0], vh[1], 0.0]), 1e9
        if init:
            rt, vr = xk[:3], xk[3:]
            rr = np.linalg.norm(rt)
            vt_est = vr + vh
            closing = -(rt @ vr) / rr
            if phase == "mid":
                rmin = min(rmin, rr)
                if rmin < c["R_ARM"]:
                    armed = True
                if armed and rr > rmin + c["D_PASS"]:
                    if c["reattack"] and npass < c["n_pass_max"]:
                        npass += 1
                        phase, armed, rmin = "turn", False, np.inf
                    else:
                        break
            elif closing > 2.0:
                phase = "mid"
            if phase == "mid" and npass == 1 and t > c["T_PASS1"] and not armed:
                break
            if phase == "turn":
                vc = c["V_RE"]
            else:
                vterm = c["V_TERM"]
                if c["V_REL"] is not None:      # limit CLOSING speed along the line of sight, not world speed
                    vterm = float(np.clip(c["V_REL"] + vt_est @ (rt / rr), 4.0, c["V_DES"]))
                vc = vterm + (c["V_DES"] - vterm) * np.clip(
                    (rr - c["R_S0"]) / (c["R_S1"] - c["R_S0"]), 0, 1)
            if phase == "mid" and rr < c["R_HAND"]:
                Om = np.cross(rt, vr) / (rt @ rt)
                sp = np.linalg.norm(vh)
                a = c["N_PN"] * np.cross(Om, vh) + c["K_SP"] * (vc - sp) * vh / max(sp, 1.0)
            else:
                tg = t_intercept(rt, vt_est, vc)
                aim = rt + vt_est * tg
                aim /= np.linalg.norm(aim)
                a = c["K_V"] * (vc * aim - vh)
            los = rt
        if c["floor"] and zh < Z_FLOOR and rr > R_FLOOR_OFF:
            a[2] += K_FZ * (Z_FLOOR - zh) - K_FD * min(vh[2], 0.0)
        an = np.linalg.norm(a)
        if an > A_MAX:
            a *= A_MAX / an

        if t >= t_on:
            T, tau = attitude_control(Rh, wm, a, los)
            Tc = np.clip(A_INV @ np.concatenate([[T], tau]), 0.0, T_MAX)
        else:
            Tc = np.zeros(4)
        Ta += (Tc - Ta) * DT / v1.TAU_M
        wr = A_MIX @ Ta

        drag = -0.5 * RHO * CD * A_REF * np.linalg.norm(v) * v
        acc = (R @ (wr[0] * ZB) + drag) / M + GRAV
        fb = np.array([0.0, 0.0, wr[0] / M]) + R.T @ drag / M
        dw = np.linalg.solve(IB, wr[1:] - np.cross(w, IB @ w))
        wm = np.clip(w + gb + SIG_GN * rng2.normal(size=3), -GYRO_RANGE, GYRO_RANGE)
        fm = np.clip(fb + ab + SIG_AN * rng2.normal(size=3), -ACC_RANGE, ACC_RANGE)
        w = w + dw * DT
        R = R @ so3_exp(w * DT)
        v = v + acc * DT
        p = p + v * DT
        Rh = Rh @ so3_exp(wm * DT)
        a_nav = Rh @ fm + GRAV
        vh = vh + a_nav * DT
        zh += vh[2] * DT
        a_acc += a_nav
        if c["nav"] == "truth":
            a_acc += acc - a_nav
            Rh, vh, wm, zh = R.copy(), v.copy(), w.copy(), p[2]
        if k % 500 == 0:
            for M_ in (R, Rh):
                U, _, Vt = np.linalg.svd(M_)
                M_[:] = U @ Vt

        ptv = ptv + vtv * DT
        d = np.linalg.norm(p - ptv)
        best = min(best, d)
        if d < R_HIT:
            hit, hit_pass, rel = True, npass, np.linalg.norm(v - vtv)
            break
        if p[2] < 0.06:                      # foam cage bounces off the ground, run continues
            p[2] = 0.06
            if v[2] < 0:
                gspd = -v[2]
                crash = crash or gspd > V_SOFT
                v[2] = -0.3 * v[2]
                v[:2] *= 0.8
                bounces += 1
        if np.linalg.norm(p) > 150:
            break

    return dict(hit=hit, hit_pass=hit_pass, rel=rel, t=t, miss=best, crash=crash,
                armed=armed, npass=npass, bounces=bounces, fov=seen / max(tot, 1))


def _job(args):
    return simulate3(*args)


def run_cells(cells, speeds, n):
    jobs = [(s, vt, prm) for prm in cells for vt in speeds for s in range(n)]
    with Pool(os.cpu_count()) as pool:
        outs = pool.map(_job, jobs, chunksize=4)
    res, i = [], 0
    for _ in cells:
        row = {}
        for vt in speeds:
            row[vt] = outs[i:i + n]
            i += n
        res.append(row)
    return res


def stats(rs, n):
    h1 = [r for r in rs if r["hit"] and r["hit_pass"] == 1]
    h2 = [r for r in rs if r["hit"]]
    soft = [r for r in h2 if r["rel"] <= V_SOFT]
    m = [r["miss"] for r in rs if not r["hit"]]
    return dict(p1=100 * len(h1) / n, p2=100 * len(h2) / n, soft=100 * len(soft) / n,
                rel=float(np.median([r["rel"] for r in h2])) if h2 else float("nan"),
                miss=float(np.median(m)) if m else 0.0,
                crash=100 * sum(r["crash"] for r in rs) / n,
                lost=100 * sum((not r["hit"]) and (not r["armed"]) and r["npass"] == 1 for r in rs) / n)


def show(title, labels, cells, res, speeds, n, t0):
    print(f"{title}  n={n}/cell  ({time.time() - t0:.0f} s)")
    print(f"{'config':34s} v_t  1pass%  <=2pass%  soft%  med_rel  med_miss  hardgnd% lost%")
    out = []
    for lab, prm, row in zip(labels, cells, res):
        for vt in speeds:
            s = stats(row[vt], n)
            print(f"{lab:34s} {vt:3d} {s['p1']:7.0f} {s['p2']:9.0f} {s['soft']:6.0f} {s['rel']:8.1f} "
                  f"{s['miss']:9.2f} {s['crash']:7.0f} {s['lost']:6.0f}")
            out.append(dict(label=lab, v_t=vt, **s))
    return out


if __name__ == "__main__":
    exp = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    over = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    t0 = time.time()
    if exp == "tune":
        speeds = [5]
        grid = [(kv, vt) for kv in (3.0, 6.0, 10.0) for vt in (16.0, 10.0)]
        cells = [dict(K_V=kv, V_TERM=vt, R_HAND=0.0) for kv, vt in grid] + [dict(R_HAND=1e9)]
        labels = [f"PIP K_V={kv:.0f} V_TERM={vt:.0f}" for kv, vt in grid] + ["pure PN (reference)"]
    elif exp == "hyb":
        speeds = [5]
        rh = (0.0, 2.0, 4.0, 6.0, 1e9)
        cells = [dict(R_HAND=r, **over) for r in rh]
        labels = ["pure PIP" if r == 0 else "pure PN" if r > 1e8 else f"hybrid R_HAND={r:.0f} m" for r in rh]
    elif exp == "final_pip":
        speeds = [2, 5, 8]
        cells = [dict(R_HAND=0.0, **over)]
        labels = ["PIP tuned, 1 pass"]
    else:
        speeds = [2, 5, 8]
        cells = [dict(reattack=True, **over)]
        labels = ["hybrid + re-attack"]
    res = run_cells(cells, speeds, n)
    out = show(exp, labels, cells, res, speeds, n, t0)
    json.dump(out, open(f"v3_{exp}.json", "w"), indent=1)
