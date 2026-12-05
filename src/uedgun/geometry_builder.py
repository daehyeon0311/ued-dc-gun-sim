"""
geometry_builder.py
===================
Builds the axisymmetric electrostatic models of the project:

    A  benchmark   -- parallel-plate capacitor (analytic reference)
    B  pasmans     -- Eindhoven / Pasmans 100 kV dc photogun diode
                      variants: 'published'  (only stated dimensions)
                                'reconstructed' (+ digitised electrode shapes)
    C  pac2013     -- RadiaBeam / UCLA 100 kV UED photogun (SUPERFISH paper)
    D  actual_gun  -- the parameterised model of *our* gun

Every dimension comes from a YAML file in ``config/`` and carries a
**provenance tag**, so a reported number can never be mistaken for a measured
one.  See :func:`parse_value` and :data:`PROVENANCE_TAGS`.

Coordinates: (r, z) in millimetres; z = 0 is the cathode emission plane, the
electrons travel towards +z, r = 0 is the symmetry axis.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import numpy as np
import yaml

from uedgun import profiles
from uedgun.femm_interface import (BlockLabel, Conductor, Edge, Model,
                                   polyline_to_edges)

CATHODE = "Cathode"
GROUND = "Ground"

# --------------------------------------------------------------------------
#  Provenance-tagged configuration values
# --------------------------------------------------------------------------
PROVENANCE_TAGS = [
    "PUBLISHED",          # explicitly stated in the cited reference
    "REFERENCE_VALUE",    # a literature value, NOT our hardware
    "FIGURE_DIGITIZED",   # measured off a published figure, not a stated dim.
    "FITTED",             # tuned so the model reproduces a published number
    "ASSUMED",            # engineering assumption made by this study
    "TO_BE_MEASURED",     # placeholder -- replace with the real drawing
    "TO_BE_CONFIRMED",    # placeholder -- plausible but unverified
    "DESIGN_INPUT",       # a requirement or a deliberate choice
]
_TAG_RE = re.compile(r"^(" + "|".join(PROVENANCE_TAGS) + r")_(.*)$")


@dataclass
class Param:
    """A configuration value together with where it came from."""

    value: float | str
    provenance: str = "DESIGN_INPUT"
    raw: str = ""

    def __float__(self):
        return float(self.value)

    @property
    def is_placeholder(self) -> bool:
        return self.provenance in ("TO_BE_MEASURED", "TO_BE_CONFIRMED")

    @property
    def is_assumption(self) -> bool:
        return self.provenance in ("TO_BE_MEASURED", "TO_BE_CONFIRMED",
                                   "ASSUMED", "FIGURE_DIGITIZED", "FITTED")

    def __repr__(self):
        return f"{self.value}<{self.provenance}>"


def parse_value(raw):
    """``11.4`` -> Param(11.4,'DESIGN_INPUT'); ``"ASSUMED_2.0"`` ->
    Param(2.0,'ASSUMED')."""
    if isinstance(raw, bool):
        return Param(raw, "DESIGN_INPUT", str(raw))
    if isinstance(raw, (int, float)):
        return Param(float(raw), "DESIGN_INPUT", str(raw))
    if isinstance(raw, str):
        m = _TAG_RE.match(raw.strip())
        if m:
            tag, rest = m.group(1), m.group(2)
            try:
                return Param(float(rest), tag, raw)
            except ValueError:
                return Param(rest, tag, raw)
        try:
            return Param(float(raw), "DESIGN_INPUT", raw)
        except ValueError:
            return Param(raw, "DESIGN_INPUT", raw)
    return Param(raw, "DESIGN_INPUT", str(raw))


class Config(dict):
    """dict of :class:`Param`; ``cfg.f('name')`` gives the float value."""

    source = ""

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        c = cls()
        c.source = os.path.abspath(path)
        for k, v in raw.items():
            c[k] = parse_value(v)
        return c

    def copy_with(self, **overrides) -> "Config":
        c = Config()
        c.source = self.source
        c.update(self)
        for k, v in overrides.items():
            c[k] = parse_value(v) if not isinstance(v, Param) else v
        return c

    def f(self, key, default=None):
        if key not in self:
            if default is None:
                raise KeyError(f"missing configuration key '{key}'")
            return float(default)
        return float(self[key].value)

    def s(self, key, default=""):
        return str(self[key].value) if key in self else default

    def prov(self, key):
        return self[key].provenance if key in self else "MISSING"

    def assumptions(self):
        return {k: v for k, v in self.items()
                if isinstance(v, Param) and v.is_assumption}

    def placeholders(self):
        return {k: v for k, v in self.items()
                if isinstance(v, Param) and v.is_placeholder}


def _conductors(v_kV: float):
    return [Conductor(CATHODE, v_kV), Conductor(GROUND, 0.0)]


def _chain(pts, bc, name, fillets=None, mesh_mm=None, no_bc_ok=False, loop=0):
    """Polyline -> edges, dropping repeated points (which would otherwise
    create zero-length segments that FEMM cannot mesh)."""
    pts = _dedupe(list(pts), tol=1e-7)
    if len(pts) < 2:
        return []
    if fillets:
        fillets = {i: r for i, r in fillets.items() if 0 < i < len(pts) - 1}
    return polyline_to_edges(pts, bc, name, fillets=fillets, mesh_mm=mesh_mm,
                             no_bc_ok=no_bc_ok, loop=loop)


def _dedupe(pts, tol=1e-9):
    out = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > tol:
            out.append(p)
    return out


# ==========================================================================
#  Generic diode assembler -- used by models B, C and D
# ==========================================================================
def assemble_diode(name, V_kV, cathode_profile, anode_profile,
                   chamber_radius, z_upstream, pipe_radius, z_pipe_end,
                   cathode_fillets=None, anode_fillets=None,
                   mesh_gap=None, mesh_electrode=None,
                   ceramic=None, meta=None) -> Model:
    """Assemble the vacuum region of an axisymmetric diode.

    Parameters
    ----------
    cathode_profile : list[(r, z)]
        The cathode / HV-electrode surface, starting **on the axis** at
        ``(0, 0)`` and running outward/upstream.  Its last point is joined to
        the upstream truncation plane ``z_upstream`` by a straight cylinder.
    anode_profile : list[(r, z)]
        The grounded anode surface, starting at the outer wall
        ``(chamber_radius, z)``, running inward across the upstream face,
        around the aperture lip and back outward across the downstream face,
        ending at ``(pipe_radius, z)``.
    ceramic : dict or None
        ``{'r_in','r_out','z0','z1','eps_r'}`` -- an insulating annulus that
        closes the upstream end between the HV stalk and the grounded wall.

    Returns
    -------
    Model
    """
    cathode_profile = _dedupe(cathode_profile)
    anode_profile = _dedupe(anode_profile)
    r_body = cathode_profile[-1][0]
    z_body = cathode_profile[-1][1]
    r_an_out = anode_profile[0][0]
    z_an_out = anode_profile[0][1]
    r_an_end = anode_profile[-1][0]
    z_an_end = anode_profile[-1][1]

    e: list[Edge] = []
    # 1. downstream end cap of the beam pipe --------------------------------
    e += _chain([(0.0, z_pipe_end), (pipe_radius, z_pipe_end)], GROUND,
                "pipe_cap")
    # 2. beam pipe wall, upstream to the end of the anode profile -----------
    e += _chain([(pipe_radius, z_pipe_end), (r_an_end, z_an_end)], GROUND,
                "pipe_wall")
    # 3. anode surface, traversed BACKWARDS (downstream face -> lip -> up) --
    e += _chain(list(reversed(anode_profile)), GROUND, "anode",
                fillets=_reverse_fillets(anode_fillets, len(anode_profile)),
                mesh_mm=mesh_electrode)
    # 4. chamber wall, from the anode outer rim upstream --------------------
    e += _chain([(r_an_out, z_an_out), (chamber_radius, z_an_out),
                 (chamber_radius, z_upstream)], GROUND, "chamber_wall")
    # 5. upstream truncation plane / ceramic --------------------------------
    if ceramic is None:
        e += _chain([(chamber_radius, z_upstream), (r_body, z_upstream)], "",
                    "upstream_truncation", no_bc_ok=True)
    else:
        e += _chain([(chamber_radius, z_upstream),
                     (ceramic["r_out"], z_upstream)], GROUND,
                    "upstream_cap_grounded")
        e += _chain([(ceramic["r_out"], z_upstream),
                     (ceramic["r_in"], z_upstream)], "",
                    "ceramic_vacuum_interface", no_bc_ok=True)
        e += _chain([(ceramic["r_in"], z_upstream), (r_body, z_upstream)],
                    CATHODE, "hv_stalk_upstream")
    # 6. HV stalk / cathode body outer cylinder -----------------------------
    e += _chain([(r_body, z_upstream), (r_body, z_body)], CATHODE, "hv_stalk")
    # 7. cathode electrode profile, traversed backwards to the axis ---------
    e += _chain(list(reversed(cathode_profile)), CATHODE, "cathode",
                fillets=_reverse_fillets(cathode_fillets,
                                         len(cathode_profile)),
                mesh_mm=mesh_electrode)
    # 8. the symmetry axis, from the cathode centre to the pipe exit --------
    #    (the cathode apex is not necessarily at z = 0: a machined central
    #    flat can sit a few micrometres below the dome's apex plane)
    e += _chain([(0.0, cathode_profile[0][1]), (0.0, z_pipe_end)], "",
                "symmetry_axis", no_bc_ok=True)

    labels = [BlockLabel(0.35 * chamber_radius,
                         0.5 * (anode_profile[0][1] + 0.0),
                         "Vacuum", mesh_mm=mesh_gap, name="vacuum")]
    materials = {"Vacuum": 1.0}

    if ceramic is not None:
        # the ceramic annulus is a separate meshed region sitting upstream of
        # the truncation plane
        z0, z1 = ceramic["z0"], ceramic["z1"]
        ri, ro = ceramic["r_in"], ceramic["r_out"]
        e += _chain([(ri, z1), (ri, z0)], CATHODE, "ceramic_inner_stalk",
                    mesh_mm=mesh_electrode, loop=1)
        e += _chain([(ri, z0), (ro, z0)], "", "ceramic_back_face",
                    no_bc_ok=True, loop=1)
        e += _chain([(ro, z0), (ro, z1)], GROUND, "ceramic_outer_wall",
                    mesh_mm=mesh_electrode, loop=1)
        materials["Ceramic"] = ceramic["eps_r"]
        labels.append(BlockLabel(0.5 * (ri + ro), 0.5 * (z0 + z1), "Ceramic",
                                 mesh_mm=mesh_gap, name="ceramic"))

    m = Model(name=name, edges=e, labels=labels, materials=materials,
              conductors=_conductors(V_kV),
              vacuum_point=(labels[0].r, labels[0].z))
    m.meta.update(meta or {})
    m.meta.update(voltage_kV=V_kV, cathode_probe=(0.0, 0.0))
    return m


def _reverse_fillets(fillets, n):
    """Fillet indices refer to the *forward* polyline; remap for reversed."""
    if not fillets:
        return None
    return {n - 1 - i: r for i, r in fillets.items() if 0 < n - 1 - i < n - 1}


# ==========================================================================
#  MODEL A -- parallel-plate benchmark
# ==========================================================================
def build_parallel_plate(cfg: Config) -> Model:
    """Two coaxial discs separated by ``gap_mm`` inside a large grounded box.

    Because both discs touch the symmetry axis the vacuum region is simply
    connected and can be traced as ONE closed loop.
    """
    V = cfg.f("voltage_kV")
    d = cfg.f("gap_mm")
    Rp = cfg.f("plate_radius_mm")
    t = cfg.f("plate_thickness_mm")
    Rdom = cfg.f("domain_radius_mm")
    zpad = cfg.f("domain_z_pad_mm")
    fr = cfg.f("plate_edge_radius_mm", 0.0)
    mesh_gap = cfg.f("gap_mesh_mm", 0.0) or None
    mesh_edge = cfg.f("electrode_mesh_mm", 0.0) or None

    e: list[Edge] = []
    e += _chain([(0.0, -zpad), (Rdom, -zpad)], GROUND, "domain_upstream_cap")
    e += _chain([(Rdom, -zpad), (Rdom, d + zpad)], GROUND, "domain_wall")
    e += _chain([(Rdom, d + zpad), (0.0, d + zpad)], GROUND,
                "domain_downstream_cap")
    e += _chain([(0.0, d + zpad), (0.0, d + t)], "", "axis_downstream",
                no_bc_ok=True)
    e += _chain([(0.0, d + t), (Rp, d + t), (Rp, d), (0.0, d)], GROUND,
                "anode", fillets={1: fr, 2: fr} if fr > 0 else None,
                mesh_mm=mesh_edge)
    e += _chain([(0.0, d), (0.0, 0.0)], "", "axis_gap", no_bc_ok=True)
    e += _chain([(0.0, 0.0), (Rp, 0.0), (Rp, -t), (0.0, -t)], CATHODE,
                "cathode", fillets={1: fr, 2: fr} if fr > 0 else None,
                mesh_mm=mesh_edge)
    e += _chain([(0.0, -t), (0.0, -zpad)], "", "axis_upstream", no_bc_ok=True)

    m = Model(name=cfg.s("model_name", "benchmark_parallel_plate"), edges=e,
              labels=[BlockLabel(0.5 * Rp, 0.5 * d, "Vacuum",
                                 mesh_mm=mesh_gap, name="vacuum")],
              materials={"Vacuum": 1.0}, conductors=_conductors(V),
              vacuum_point=(0.5 * Rp, 0.5 * d))
    m.meta.update(analytic_E_MVm=abs(V) / d,   # kV/mm is numerically MV/m
                  gap_mm=d, voltage_kV=V, plate_radius_mm=Rp,
                  cathode_probe=(0.0, 0.0), anode_probe=(0.0, d),
                  family="benchmark", cfg=cfg)
    return m


# ==========================================================================
#  MODEL B -- Eindhoven / Pasmans 100 kV dc photogun diode
# ==========================================================================
def _sphere_cone_cathode(nose_R, cone_slope, r_cone_max, shoulder_R,
                         r_body, n_arc=28):
    """Cathode profile: spherical nose -> tangent cone -> rounded shoulder.

    ``cone_slope`` is |dz/dr| of the cone (the surface recedes from the anode
    as r grows).  Returns a polyline starting at (0, 0).
    """
    r_t = nose_R * cone_slope / math.sqrt(1.0 + cone_slope ** 2)  # tangency
    pts = []
    for i in range(n_arc + 1):
        r = r_t * i / n_arc
        pts.append((r, math.sqrt(max(nose_R ** 2 - r ** 2, 0.0)) - nose_R))
    z_t = pts[-1][1]
    pts.append((r_cone_max, z_t - cone_slope * (r_cone_max - r_t)))
    # rounded shoulder turning the cone into the body cylinder
    z_shoulder = pts[-1][1] - shoulder_R
    pts.append((r_body, z_shoulder))
    # a straight run along the body cylinder, so that the junction with the
    # HV stalk added by assemble_diode() is collinear (no sharp corner, and
    # therefore no artificial field singularity there)
    pts.append((r_body, z_shoulder - 12.0))
    return pts



def _cad_profiles(cfg, Rcham, Rpipe, z_pipe):
    """Electrode profiles read from user-supplied profile files
    (``cad_cathode_profile`` / ``cad_anode_profile`` in the config; format in
    :mod:`uedgun.profiles`).

    In the original study these files held the outline digitised from the
    mechanical drawing of the Eindhoven diode (van Oudheusden, PhD thesis
    2010, Fig. 4.7), whose two printed dimensions ("11,4" and "16") agree on
    an isotropic scale to 1.5 %.  Those digitised curves are not
    redistributed; the repository ships generic synthetic examples instead.
    """
    cath = profiles.load_profile(cfg.s("cad_cathode_profile",
                                       "example_cathode_profile.csv"))
    an = profiles.load_profile(cfg.s("cad_anode_profile",
                                     "example_anode_profile.csv"))
    r_max = cfg.f("cad_cathode_rmax_mm")
    cath = cath[cath[:, 1] <= r_max]
    step = max(1, len(cath) // 110)
    cpts = [(float(r), float(z)) for z, r in cath[::step]]
    cpts[0] = (0.0, 0.0)

    # ---- the machined flat at the centre of the cathode -------------------
    # Pasmans et al. state "the cathode has a flat circular area in the center
    # with a diameter of 1 mm", produced by single-point diamond turning.  The
    # dome sags only r^2/2R = 5.2 um over that radius, so the drawing cannot
    # show it -- but it sits exactly where the electrons are emitted.
    #   'none'  : ignore it (the surface is the pure dome)
    #   'flush' : the flat is cut level with the dome at r = a, i.e. a 5.2 um
    #             deep dimple, no step
    #   'proud' : the flat lies in the dome's apex plane z = 0, so its rim
    #             stands 5.2 um proud of the dome -- a small circular step,
    #             rounded with `cathode_flat_edge_radius_mm`
    a = cfg.f("cathode_centre_flat_radius_mm", 0.0)
    mode = cfg.s("cathode_centre_flat_mode", "none").strip().lower()
    if a > 0.0 and mode in ("flush", "proud"):
        Rn = cfg.f("cad_nose_radius_mm")
        z_s = lambda x: (Rn * Rn - x * x) ** 0.5 - Rn
        rho = cfg.f("cathode_flat_edge_radius_mm")
        rest = [q for q in cpts if q[0] > a + 4.0 * rho]
        head = []
        if mode == "flush":
            zf = z_s(a)
            head = [(0.0, zf), (max(a - rho, 0.6 * a), zf)]
            for i in range(1, 9):          # blend into the dome over 4*rho
                rr = a + (3.0 * rho) * i / 8.0
                head.append((rr, z_s(rr)))
        else:
            head = [(0.0, 0.0), (max(a - rho, 0.6 * a), 0.0)]
            for i in range(1, 7):          # rounded rim, radius rho
                th = (math.pi / 2.0) * i / 6.0
                head.append((a - rho + rho * math.sin(th),
                             -rho + rho * math.cos(th)))
            drop = -rho
            while drop > z_s(a) + 1e-9:    # the short vertical land
                drop -= max(rho, 1e-3)
                head.append((a, max(drop, z_s(a))))
            for i in range(1, 9):
                rr = a + (3.0 * rho) * i / 8.0
                head.append((rr, z_s(rr)))
        cpts = _dedupe(head + rest, tol=1e-7)
    # continue along the body cylinder so the join with the HV stalk is smooth
    cpts.append((cpts[-1][0], cpts[-1][1] - 12.0))

    # the file runs: upstream face (r descending) -> nose tip -> downstream
    # face (r ascending).  Split it there and clip the downstream branch at
    # the beam-pipe radius, otherwise the polyline doubles back on itself and
    # FEMM ends up with an unlabelled second region.
    turn = int(np.argmin(an[:, 1]))
    upst, down = an[:turn + 1], an[turn:]
    down = down[down[:, 1] <= Rpipe]
    step_u = max(1, len(upst) // 55)
    step_d = max(1, len(down) // 28)
    apts = [(Rcham, float(upst[0, 0]))]
    apts += [(float(r), float(z)) for z, r in upst[::step_u]]
    apts.append((float(an[turn, 1]), float(an[turn, 0])))     # the nose tip
    apts += [(float(r), float(z)) for z, r in down[::step_d]]
    apts.append((Rpipe, float(down[-1, 0])))
    return _dedupe(cpts), _dedupe(apts)


def build_pasmans(cfg: Config, variant: str = "reconstructed") -> Model:
    """Eindhoven 100 kV dc photogun diode (Pasmans PRAB 19, 103403 (2016);
    van Oudheusden PhD thesis 2010, Sec. 4.2 and Fig. 4.6)."""
    V = cfg.f("voltage_kV")
    gap = cfg.f("gap_mm")
    Rap = cfg.f("anode_aperture_radius_mm")
    Rcham = cfg.f("chamber_radius_mm")
    Rpipe = cfg.f("beampipe_radius_mm")
    z_pipe_end = cfg.f("beampipe_end_z_mm")
    z_up = cfg.f("upstream_truncation_z_mm")
    mesh_gap = cfg.f("gap_mesh_mm", 0.0) or None
    mesh_el = cfg.f("electrode_mesh_mm", 0.0) or None
    anode_lip = cfg.f("anode_edge_radius_mm")

    if variant == "cad":
        # ---- geometry read from user-supplied profile files ---------------
        cath, anode = _cad_profiles(cfg, Rcham, Rpipe, z_pipe_end)
        cath_f = {len(cath) - 2: cfg.f("cad_shoulder_radius_mm")}
        anode_f = None
        note = ("electrode profiles read from "
                f"'{cfg.s('cad_cathode_profile', 'example_cathode_profile.csv')}'"
                " and "
                f"'{cfg.s('cad_anode_profile', 'example_anode_profile.csv')}'")
        m = assemble_diode(
            name="pasmans_cad", V_kV=V,
            cathode_profile=cath, anode_profile=anode,
            chamber_radius=Rcham, z_upstream=z_up,
            pipe_radius=Rpipe, z_pipe_end=z_pipe_end,
            cathode_fillets=cath_f, anode_fillets=anode_f,
            mesh_gap=mesh_gap, mesh_electrode=mesh_el,
            meta=dict(family="pasmans", variant=variant, gap_mm=gap,
                      anode_aperture_radius_mm=Rap, note=note, cfg=cfg,
                      reference_E_cathode_MVm=cfg.f("reference_E_cathode_MVm"),
                      reference_E_cathode_thesis_MVm=cfg.f(
                          "reference_E_cathode_thesis_MVm"),
                      vd_MVm=abs(V) / gap))
        return m

    if variant == "published":
        # ---- only the explicitly stated dimensions -----------------------
        Rc = cfg.f("published_cathode_radius_mm")
        f_c = cfg.f("published_cathode_edge_radius_mm")
        t_an = cfg.f("anode_thickness_mm")
        cath = [(0.0, 0.0), (Rc, 0.0), (Rc, -8.0)]
        cath_f = {1: f_c}
        anode = [(Rcham, gap), (Rap, gap), (Rap, gap + t_an),
                 (Rpipe, gap + t_an)]
        anode_f = {1: anode_lip, 2: anode_lip}
        note = ("flat cathode disc and flat anode plate -- the ONLY geometry "
                "supported by the numbers printed in the paper")
    else:
        # ---- parametric cathode (sphere + cone, parameters measured off
        #      thesis Fig. 4.6) + anode faces from profile files -----------
        nose_R = cfg.f("cathode_nose_radius_mm")
        slope = cfg.f("cathode_cone_slope")
        r_cone = cfg.f("cathode_cone_rmax_mm")
        sh_R = cfg.f("cathode_shoulder_radius_mm")
        r_body = cfg.f("cathode_body_radius_mm")
        cath = _sphere_cone_cathode(nose_R, slope, r_cone, sh_R, r_body)
        cath_f = {len(cath) - 3: sh_R, len(cath) - 2: sh_R}
        anode = _digitised_anode(
            gap, Rap, Rcham, Rpipe,
            cfg.s("reconstructed_anode_upstream_profile",
                  "example_anode_upstream.csv"),
            cfg.s("reconstructed_anode_downstream_profile",
                  "example_anode_downstream.csv"),
            cfg.f("anode_downstream_z_mm"))
        anode_f = None
        note = ("sphere-cone cathode with FIGURE_DIGITIZED parameters; anode "
                "faces read from profile files")

    m = assemble_diode(
        name=f"pasmans_{variant}", V_kV=V,
        cathode_profile=cath, anode_profile=anode,
        chamber_radius=Rcham, z_upstream=z_up,
        pipe_radius=Rpipe, z_pipe_end=z_pipe_end,
        cathode_fillets=cath_f, anode_fillets=anode_f,
        mesh_gap=mesh_gap, mesh_electrode=mesh_el,
        meta=dict(family="pasmans", variant=variant, gap_mm=gap,
                  anode_aperture_radius_mm=Rap, note=note, cfg=cfg,
                  reference_E_cathode_MVm=cfg.f("reference_E_cathode_MVm"),
                  reference_E_cathode_thesis_MVm=cfg.f(
                      "reference_E_cathode_thesis_MVm"),
                  vd_MVm=abs(V) / gap))
    return m


def _digitised_anode(gap, Rap, Rcham, Rpipe, csv_left, csv_right, z_dn):
    """Anode profile assembled from two profile files.

    In the original study these held the anode outline digitised from
    Fig. 4.6 of van Oudheusden's thesis (not redistributed here).  The
    upstream (cathode-facing) face is read from ``csv_left`` and the
    downstream face from ``csv_right``; both files hold ``z_mm, r_mm`` pairs in
    the same (r, z) frame used everywhere else (z = 0 at the cathode plane).
    The flat part of the upstream face is extended outward to ``Rcham`` and
    the downstream face is extended to the beam-pipe radius.
    """
    L = profiles.load_profile(csv_left)                      # columns: z, r
    R = profiles.load_profile(csv_right)
    # ---- upstream face: from large r inward to the aperture lip ----------
    Lz, Lr = L[:, 0], L[:, 1]
    o = np.argsort(-Lr)
    Lz, Lr = Lz[o], Lr[o]
    up = [(Rcham, float(Lz[0]))]
    step = max(1, len(Lr) // 60)
    for i in range(0, len(Lr), step):
        up.append((float(Lr[i]), float(Lz[i])))
    up.append((Rap, gap))
    # ---- downstream face: from the lip back out to the beam pipe ---------
    Rz, Rr = R[:, 0], R[:, 1]
    keep = Rr < 0.95 * Lr.max()          # drop the part that duplicates 'up'
    Rz, Rr = Rz[keep], Rr[keep]
    o = np.argsort(Rr)
    Rz, Rr = Rz[o], Rr[o]
    dn = []
    step = max(1, len(Rr) // 40)
    for i in range(0, len(Rr), step):
        if Rz[i] > gap + 0.2:
            dn.append((float(Rr[i]), float(Rz[i])))
    dn.append((Rpipe, z_dn))
    return _dedupe(up + dn)


# ==========================================================================
#  MODEL C -- RadiaBeam / UCLA PAC2013 photogun
# ==========================================================================
def build_pac2013(cfg: Config) -> Model:
    """100 kV UED photogun of Threlkeld/Faillace/Boucher/Musumeci, PAC2013
    TUPSM28 -- flat 10 mm copper cathode in a hollow aluminium holder with a
    rounded outer edge, grounded stainless-steel vessel/anode, Macor cone."""
    V = cfg.f("voltage_kV")
    gap = cfg.f("gap_mm")
    Rc = cfg.f("cathode_flat_radius_mm")
    Rh_flat = cfg.f("holder_flat_radius_mm")
    Redge = cfg.f("holder_edge_radius_mm")
    Rap = cfg.f("anode_aperture_radius_mm")
    t_an = cfg.f("anode_thickness_mm")
    lip = cfg.f("anode_edge_radius_mm")
    Rcham = cfg.f("chamber_radius_mm")
    Rpipe = cfg.f("beampipe_radius_mm")
    z_pipe_end = cfg.f("beampipe_end_z_mm")
    z_up = cfg.f("upstream_truncation_z_mm")
    mesh_gap = cfg.f("gap_mesh_mm", 0.0) or None
    mesh_el = cfg.f("electrode_mesh_mm", 0.0) or None

    # cathode disc + flat holder annulus + true round edge + body cylinder.
    # A fillet of radius Redge between the flat face and the body cylinder
    # fixes the body radius at Rh_flat + Redge, which is exactly what
    # "a hollow cylinder with a round edge" means.
    Rbody = Rh_flat + Redge
    cath = [(0.0, 0.0), (Rbody, 0.0), (Rbody, -abs(z_up) * 0.5)]
    cath_f = {1: Redge}

    anode = [(Rcham, gap), (Rap, gap), (Rap, gap + t_an), (Rpipe, gap + t_an)]
    anode_f = {1: lip, 2: lip}

    ceramic = None
    if cfg.f("include_macor_cone", 0.0) > 0.5:
        ceramic = dict(r_in=Rbody, r_out=Rcham,
                       z0=z_up - cfg.f("macor_thickness_mm"), z1=z_up,
                       eps_r=cfg.f("macor_relative_permittivity"))

    m = assemble_diode(
        name="pac2013_reconstructed", V_kV=V,
        cathode_profile=cath, anode_profile=anode,
        chamber_radius=Rcham, z_upstream=z_up,
        pipe_radius=Rpipe, z_pipe_end=z_pipe_end,
        cathode_fillets=cath_f, anode_fillets=anode_f,
        mesh_gap=mesh_gap, mesh_electrode=mesh_el, ceramic=ceramic,
        meta=dict(family="pac2013", gap_mm=gap, cfg=cfg,
                  cathode_flat_radius_mm=Rc,
                  holder_edge_radius_mm=Redge,
                  reference_E_cathode_MVm=cfg.f("reference_E_cathode_MVm"),
                  reference_E_max_MVm=cfg.f("reference_E_max_MVm"),
                  vd_MVm=abs(V) / gap,
                  note=("figure-based reconstruction: only the cathode disc "
                        "diameter (10 mm) and the ~1 cm gap are stated in the "
                        "paper; the holder edge radius is FITTED")))
    return m


# ==========================================================================
#  MODEL D -- our actual UED photogun (fully parameterised)
# ==========================================================================
def build_actual_gun(cfg: Config) -> Model:
    """The parameterised model of the home keV-UED 100 kV dc photogun.

    Replace the values in ``config/actual_gun.yaml`` when the real drawing
    becomes available; nothing else has to change.
    """
    V = cfg.f("voltage_kV")
    gap = cfg.f("gap_mm")
    Rc = cfg.f("cathode_flat_radius_mm")
    Rhold = cfg.f("cathode_holder_radius_mm")
    fed = cfg.f("cathode_edge_radius_mm")
    Rstalk = cfg.f("hv_stalk_radius_mm")
    L_hold = cfg.f("cathode_holder_length_mm")
    Rap = cfg.f("anode_aperture_radius_mm")
    t_an = cfg.f("anode_thickness_mm")
    lip = cfg.f("anode_edge_radius_mm")
    Rcham = cfg.f("chamber_radius_mm")
    Rpipe = cfg.f("beampipe_radius_mm")
    z_pipe_end = cfg.f("beampipe_end_z_mm")
    z_up = cfg.f("upstream_truncation_z_mm")
    mesh_gap = cfg.f("gap_mesh_mm", 0.0) or None
    mesh_el = cfg.f("electrode_mesh_mm", 0.0) or None

    # cathode face (flat, radius Rc) -> holder flat annulus -> rounded edge
    # -> holder cylinder -> taper down to the HV stalk
    taper = max(4.0, abs(Rhold - Rstalk))
    shape = cfg.s("cathode_profile_type", "flat").strip().lower()
    if shape == "shaped":
        # Eindhoven-style shaping: a large spherical nose blending
        # tangentially into a shallow cone, so that the whole cathode-facing
        # surface is smoothly curved and there is no rim to concentrate the
        # field.
        cath = _sphere_cone_cathode(cfg.f("cathode_nose_radius_mm"),
                                    cfg.f("cathode_cone_slope"),
                                    cfg.f("cathode_cone_rmax_mm"),
                                    cfg.f("cathode_shoulder_radius_mm"),
                                    cfg.f("cathode_body_radius_mm"))
        sh = cfg.f("cathode_shoulder_radius_mm")
        cath_f = {len(cath) - 3: sh, len(cath) - 2: sh}
    else:
        cath = [(0.0, 0.0), (Rhold, 0.0), (Rhold, -L_hold),
                (Rstalk, -L_hold - taper), (Rstalk, -L_hold - taper - 12.0)]
        cath_f = {1: fed, 2: min(fed, 3.0), 3: min(fed, 3.0)}

    anode = [(Rcham, gap), (Rap, gap), (Rap, gap + t_an), (Rpipe, gap + t_an)]
    anode_f = {1: lip, 2: lip}

    ceramic = None
    if cfg.f("include_ceramic_insulator", 1.0) > 0.5:
        z_ins = cfg.f("ceramic_insulator_z_mm")
        t_ins = cfg.f("ceramic_insulator_thickness_mm")
        # the insulator seals against the HV electrode body, whatever radius
        # the chosen cathode profile ends at
        r_body = cath[-1][0]
        ceramic = dict(r_in=r_body, r_out=Rcham, z0=z_ins - t_ins, z1=z_ins,
                       eps_r=cfg.f("ceramic_relative_permittivity"))
        z_up = z_ins

    m = assemble_diode(
        name="actual_gun", V_kV=V,
        cathode_profile=cath, anode_profile=anode,
        chamber_radius=Rcham, z_upstream=z_up,
        pipe_radius=Rpipe, z_pipe_end=z_pipe_end,
        cathode_fillets=cath_f, anode_fillets=anode_f,
        mesh_gap=mesh_gap, mesh_electrode=mesh_el, ceramic=ceramic,
        meta=dict(family="actual_gun", gap_mm=gap, cfg=cfg,
                  cathode_flat_radius_mm=Rc,
                  cathode_profile_type=shape,
                  anode_aperture_radius_mm=Rap,
                  target_cathode_field_MVm=cfg.f("target_cathode_field_MVm"),
                  vd_MVm=abs(V) / gap))
    return m


# ==========================================================================
#  dispatch
# ==========================================================================
BUILDERS = {
    "benchmark": lambda cfg, **kw: build_parallel_plate(cfg),
    "pasmans": lambda cfg, variant="reconstructed", **kw:
        build_pasmans(cfg, variant),
    "pac2013": lambda cfg, **kw: build_pac2013(cfg),
    "actual_gun": lambda cfg, **kw: build_actual_gun(cfg),
}


def build(family: str, cfg: Config, **kw) -> Model:
    return BUILDERS[family](cfg, **kw)
