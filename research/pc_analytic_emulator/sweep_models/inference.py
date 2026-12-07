"""Conservative deployment of the calibrated neutral-field model families."""
from functools import cached_property
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator import late_candidate as reference
from research.pc_analytic_emulator.late_neutral import _ShapeInputs, _bounded_mass, _weighted_mean
from research.pc_analytic_emulator.late_voxels import voxel_delta

from . import local_models, operator_models, transport_models, phase


MODULES = (local_models, operator_models, transport_models)
CONTROLS = ("frozen_v2", "incumbent", "mass_only", "linear_modes", "median_trees")
SCHEMA = "neutral-field-search-v1"


def registry():
    methods = {name: mod for mod in MODULES for name in mod.variants()}
    if len(methods) != sum(len(mod.variants()) for mod in MODULES) or set(methods).intersection(CONTROLS):
        raise ValueError("Spatial model names must be unique")
    return methods


def version():
    root = Path(__file__).resolve().parent
    return {**reference.code_version(), **{p.name:reference.sha(p) for p in sorted(root.glob("*.py"))
                                          if not p.name.startswith("test_")}}


def _budget_coordinates(features):
    base, load, floor, es, vol_es, vol_base, deficit, island_es, island_base = features
    return np.array([np.log(base+1e-7), np.log1p(load), np.log(es+1e-7),
                     np.log(vol_base+1e-7), np.log(deficit+1e-7), np.log(island_base+1e-7)])


def fit_inventory(examples):
    """Regularized local regression on the feasible positive inventory above the floor."""
    features, corrections = [], []
    for source, cap, es, base, truth, _, _ in examples:
        f = reference.budget_features(source,cap,es,base)
        actual = _weighted_mean(truth,cap)
        if f[0] <= f[2]+1e-7 or actual <= f[2]+1e-7:
            continue
        features.append(_budget_coordinates(f))
        corrections.append(np.log((actual-f[2])/(f[0]-f[2])))
    if not features:
        return {"coordinates":[], "corrections":[], "scale":[]}
    return {"coordinates":np.asarray(features).tolist(), "corrections":corrections,
            "scale":np.maximum(np.ptp(features,axis=0),.35).tolist()}


def inventory(model, f, incumbent):
    # Retain the calibrated endpoint decision. Extrapolate to the original
    # inventory outside the neighborhood represented by the training examples.
    if incumbent == 0. or f[0] <= f[2]+1.e-7 or not model["coordinates"]:
        return incumbent
    distance = (_budget_coordinates(f)-model["coordinates"])/np.asarray(model["scale"])
    distance = np.sqrt(np.mean(distance**2,axis=1))
    weight = np.exp(-.5*(distance/.22)**2)
    if weight.sum() < 1.e-6:
        return incumbent
    log_change = np.dot(weight,model["corrections"])/(weight.sum()+.15)
    estimate = f[2]+(f[0]-f[2])*np.exp(np.clip(log_change,-3.,3.))
    return float(np.clip(estimate, f[2], 1.))


class Context:
    """Shared calculations for candidates evaluated on the same unlabeled field."""
    def __init__(self, incumbent, inputs, baseline, redshift, box):
        self.model, self.inputs, self.base = incumbent, inputs, baseline
        self.z, self.box = redshift, box
        self.source = inputs["source"]
        self.cap = inputs["capacity"]
        self.es = inputs["native_es_xHI"]
        if self.cap.shape != (incumbent["dimension"],)*3 or box != incumbent["box_len"]:
            raise ValueError("Prediction requires the geometry used during fitting")
        self.neutral = baseline["xHI"]
        self.f = reference.budget_features(self.source,self.cap,self.es,self.neutral)
        self.w = reference.late_weight(self.f[0])
        self.transport_bank = None

    def prepare_comparison(self, models):
        if not self.w or self.initial_target == 0.:
            return
        names = set(transport_models.variants())
        parts = [p for m in models for p in m["components"]]
        parts.extend(m["phase_head"]["component"] for m in models
                     if m.get("phase_head",{}).get("kind")=="regressor")
        params = {p["name"]:p["parameters"] for p in parts if p["name"] in names}
        if len(params) > 1:
            self.transport_bank = transport_models.prepare(self.source,self.cap,self.es,self.neutral,
                                                         self.z,self.box,tuple(params.values()))

    @cached_property
    def incumbent(self):
        return reference.predict(self.model,self.inputs,self.base,redshift=self.z,box_len=self.box)

    @cached_property
    def data(self):
        return _ShapeInputs(self.source,self.cap,self.es,self.neutral,self.box)

    @cached_property
    def upper(self):
        return reference.local_bound(self.source,self.cap,self.z,self.box)

    @cached_property
    def counts(self):
        return np.sum(self.source,dtype=np.longdouble), np.sum(self.cap,dtype=np.longdouble)

    @cached_property
    def inventory_bound(self):
        return float(np.sum(self.cap*self.upper,dtype=np.longdouble)/self.counts[1])

    @cached_property
    def initial_target(self):
        return reference.predict_neutral_mass(self.model["budget"],self.f)

    @cached_property
    def linear_delta(self):
        response = np.zeros_like(self.neutral,dtype=float)
        for w, direction in zip(self.model["spatial"]["weights"],self.data.directions()):
            response += w*direction
        return response

    @cached_property
    def median_delta(self):
        return voxel_delta(self.model["voxels"],self.source,self.cap,self.es,self.neutral,self.box)

    def field(self, raw, target):
        if not np.isfinite(raw).all() or raw.shape != self.neutral.shape:
            raise ValueError("Invalid spatial proposal")
        if target == 0:
            neutral = np.zeros_like(self.neutral)
        else:
            neutral = _bounded_mass(raw,self.data.mobility,self.data.density,self.upper,target)
        if (np.min(neutral)<0 or np.any(neutral>self.upper)
                or abs(_weighted_mean(neutral,self.cap)-target)>5e-14):
            raise FloatingPointError("Invalid mass or local neutral bound after projection")
        ion = self.w*(1-neutral)+(1-self.w)*self.base["xHII"]
        emitted, atoms = self.counts
        used = np.clip(atoms*(1-np.longdouble(target)),0,min(emitted,atoms))
        reserve = self.w*(emitted-used)+(1-self.w)*np.longdouble(self.base["predicted_unabsorbed_photons"])
        absorbed = float(np.clip(emitted-reserve,0,min(emitted,atoms)))
        if np.longdouble(absorbed)>min(emitted,atoms):
            absorbed = float(np.nextafter(absorbed,0.))
        return dict(self.base,xHI=1-ion,xHII=ion,predicted_unabsorbed_photons=float(reserve),
                    predicted_absorbed_photons=absorbed,
                    absorption_efficiency=absorbed/float(min(atoms,emitted)) if emitted else 1.)

    def one(self, component, alternative):
        name = component["name"]
        if name == "frozen_v2":
            return self.base
        if not self.w or (name=="incumbent" and not alternative):
            return self.incumbent
        target = self.initial_target
        spatial_inventory = alternative is not None and alternative.get("mode")=="spatial"
        if alternative and not spatial_inventory:
            target = inventory(alternative,self.f,target)
        target = max(self.f[2], min(self.inventory_bound,target))
        if target == 0:
            return self.incumbent
        if name == "incumbent":
            raw = self.data.at_mass(target)+.25*self.linear_delta+.75*self.median_delta
        elif name == "mass_only":
            raw = self.data.at_mass(target)
        elif name == "linear_modes":
            raw = self.data.at_mass(target)+self.linear_delta
        elif name == "median_trees":
            raw = self.data.at_mass(target)+self.median_delta
        else:
            family = registry()[name]
            if family is transport_models and self.transport_bank is not None:
                raw = family.raw_from(component["parameters"],self.transport_bank)
            else:
                raw = family.raw(component["parameters"],self.source,self.cap,self.es,self.neutral,
                                 self.z,self.box,target)
        raw = np.asarray(raw,dtype=float)
        if spatial_inventory:
            inferred = _weighted_mean(np.clip(raw,0.,self.upper),self.cap)
            mix = float(alternative.get("weight",1.))
            if not 0 <= mix <= 1:
                raise ValueError("Spatial inventory blend must be in [0,1]")
            if inferred>0:
                target = max(self.f[2],min(self.inventory_bound,(1.-mix)*target+mix*inferred))
        return self.field(raw,target)


def predict(model, inputs, base, *, redshift, box_len, context=None):
    ctx = context if context is not None else Context(model["incumbent"],inputs,base,redshift,box_len)
    parts = model["components"]
    results = [ctx.one(p,model.get("alternative_inventory")) for p in parts]
    if len(results)==1 or all(p is results[0] for p in results):
        field = results[0]
    else:
        weights = np.asarray(model["weights"])
        if len(weights)!=len(results) or np.any(weights<0) or not np.isclose(weights.sum(),1.,rtol=0,atol=1e-14):
            raise ValueError("Expected a convex ensemble")
        ion = sum(w*r["xHII"] for w,r in zip(weights,results))
        counts = {k:float(sum(w*r[k] for w,r in zip(weights,results))) for k in reference.SCALARS}
        field = dict(base,xHI=1-ion,xHII=ion,**counts)
    head = model.get("phase_head")
    if head is None or not ctx.w or not np.any(field["xHI"]):
        return field
    if head["kind"] == "regressor":
        chosen = ctx.one(head["component"],None)["xHI"]>=.5
    else:
        chosen = phase.mask(head["parameters"],ctx.source,ctx.cap,ctx.es,ctx.neutral,ctx.z,ctx.box)
    if np.array_equal(chosen,field["xHI"]>=.5):
        return field
    target = _weighted_mean(field["xHI"],ctx.cap)
    neutral = phase.project_mask(field["xHI"],chosen,ctx.data.density,ctx.data.mobility,ctx.upper,target)
    ion = 1.-neutral
    return dict(field,xHI=1.-ion,xHII=ion)


def load(path):
    model = reference.read(path)
    if (model["schema"]!=SCHEMA or model["implementation"]!=version()
            or model["incumbent"]["implementation"]!=reference.code_version()):
        raise ValueError("Model implementation differs from the frozen artifacts")
    return model
