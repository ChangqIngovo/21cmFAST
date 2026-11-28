"""Periodic neutral-island topology for a previously scored frozen model."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage


def periodic_labels(mask):
    """Label the 6-connected components of a 3D periodic mask."""
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 1))
    if count <= 1:
        return labels, np.bincount(labels.ravel(), minlength=count+1)
    parent = np.arange(count+1, dtype=np.int32)

    def root(label):
        while parent[label] != label:
            parent[label] = parent[parent[label]]
            label = parent[label]
        return label

    for axis in range(3):
        opposite = np.stack([labels.take(0, axis=axis), labels.take(-1, axis=axis)], axis=-1).reshape(-1,2)
        valid = (opposite[:,0]>0) & (opposite[:,1]>0) & (opposite[:,0]!=opposite[:,1])
        for a,b in np.unique(opposite[valid], axis=0):
            left, right = root(a), root(b)
            if left != right:
                parent[right] = left
    # The nonperiodic labels were contiguous, hence every final root has voxels.
    roots = np.fromiter((root(i) for i in range(count+1)), dtype=np.int32, count=count+1)
    _, ids = np.unique(roots, return_inverse=True)
    labels = ids.astype(np.int32)[labels]
    return labels, np.bincount(labels.ravel(), minlength=int(ids.max())+1)


def axis_chords(mask):
    """Count maximal periodic axis-aligned neutral segments with equal weight per chord.

    A line that is neutral for its entire length contributes one box-length
    chord and is marked as censored. Other chords may wrap around a box face.
    """
    n = mask.shape[0]
    histogram = np.zeros(n+1, dtype=np.int64)
    censored = 0
    for axis in range(3):
        lines = np.moveaxis(mask,axis,-1).reshape(-1,n)
        previous = np.roll(lines,1,axis=1)
        starts = np.flatnonzero(lines & ~previous)
        ends = np.flatnonzero(~lines & previous)
        if len(starts):
            groups = starts // n
            after = np.searchsorted(ends,starts)
            following = ends[np.minimum(after,len(ends)-1)]
            wrap = (after == len(ends)) | (following//n != groups)
            following[wrap] = ends[np.searchsorted(ends,n*groups[wrap])]
            lengths = (following-starts) % n
            histogram += np.bincount(lengths,minlength=n+1)
        full = int(lines.all(axis=1).sum())
        histogram[n] += full
        censored += full
    if int(np.arange(n+1) @ histogram) != 3*np.count_nonzero(mask):
        raise AssertionError("Neutral chord lengths disagree with mask occupancy")
    return histogram, censored


class Islands:
    def __init__(self, xhi, dx):
        fraction = np.asarray(xhi)
        if (fraction.ndim != 3 or len(set(fraction.shape)) != 1 or not fraction.size or
                not np.isfinite(fraction).all() or np.min(fraction) < 0 or np.max(fraction) > 1 or
                not np.isfinite(dx) or dx <= 0):
            raise ValueError("Expected a finite cubic neutral fraction and positive cell size")
        self.mask = fraction >= .5
        self.labels, self.sizes = periodic_labels(self.mask)
        self.hist, self.censored = axis_chords(self.mask)
        self.neutral = int(np.count_nonzero(self.mask))
        self.dx = float(dx)
        self.largest = int(np.argmax(self.sizes[1:])+1) if self.neutral else 0
        self.largest_size = int(self.sizes[self.largest]) if self.neutral else 0
        self.cdf = self.hist.cumsum()/self.hist.sum() if self.hist.sum() else None

    def summary(self):
        return dict(neutral_cells=self.neutral,components=len(self.sizes)-1,
                    largest_component_cells=self.largest_size,largest_component_cMpc3=self.largest_size*self.dx**3,
                    largest_fraction_of_neutral_cells=self.largest_size/self.neutral if self.neutral else None,
                    chord_counts_by_cell_length=self.hist[1:].tolist(),
                    full_box_chords=self.censored, chords=int(self.hist.sum()),
                    median_chord_cMpc=self.dx*np.searchsorted(self.cdf,.5) if self.cdf is not None else None)


def compare(truth, estimate):
    total = int(np.count_nonzero(truth.mask | estimate.mask))
    errors = int(np.count_nonzero(truth.mask != estimate.mask))
    iou = 1-errors/total if total else None
    if truth.largest and estimate.largest:
        # Match the largest reference island to whichever estimated island gives maximum IoU.
        intersections = np.bincount(estimate.labels[truth.labels==truth.largest],
                                    minlength=len(estimate.sizes))[1:]
        matched = float(np.max(intersections/(truth.largest_size+estimate.sizes[1:]-intersections)))
    else:
        matched = 0. if truth.largest else None
    ksd = float(np.max(np.abs(truth.cdf-estimate.cdf))) if (truth.cdf is not None and estimate.cdf is not None) else None
    return dict(mask_iou=iou, phase_disagreement=errors/truth.mask.size,
                empty_mask_mismatch=bool(truth.neutral) != bool(estimate.neutral),
                largest_teacher_island_best_iou=matched, max_abs_chord_cdf_error=ksd,
                absolute_component_count_error=abs(len(truth.sizes)-len(estimate.sizes)),
                absolute_largest_volume_error_cMpc3=abs(truth.largest_size-estimate.largest_size)*truth.dx**3)


def summarize(rows):
    measures = ("mask_iou","phase_disagreement","largest_teacher_island_best_iou","max_abs_chord_cdf_error",
                "absolute_component_count_error","absolute_largest_volume_error_cMpc3")
    seeds = sorted({r["seed"] for r in rows})
    summary = {}
    for name in ("frozen_v2","incumbent","winner"):
        seed_values = {}
        for seed in seeds:
            data=[r[name]["vs_teacher"] for r in rows if r["seed"]==seed]
            def defined_mean(key):
                vals=[d[key] for d in data if d[key] is not None]
                return float(np.mean(vals)) if vals else None
            seed_values[str(seed)]={k:defined_mean(k) for k in measures}
        means={}
        for k in measures:
            available=[d[k] for d in seed_values.values() if d[k] is not None]
            means[k]=float(np.mean(available)) if available else None
        summary[name]=dict(equal_seed_means=means,by_seed=seed_values,
                           empty_mismatches=sum(r[name]["vs_teacher"]["empty_mask_mismatch"] for r in rows))
    return summary


def evaluate(manifest, model_path, score_path, output):
    import research.pc_analytic_emulator as package
    package.__path__.append(str(Path(__file__).resolve().parents[2]))
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.sweep_models import inference, search

    scored=ref.read(score_path)
    split=scored["split"]
    if (split not in ("blind","regression") or scored["used_for_model_selection"] is not False
            or scored["frozen_before_scoring"] is not True or scored["teacher_calls_in_inference"]!=0
            or scored["expected_coverage_verified"] is not True or scored["manifest_sha256"]!=ref.sha(manifest)
            or scored["model_sha256"]!=ref.sha(model_path)):
        raise ValueError("Provide the completed independent score report from these frozen weights and fields")
    shell_model=None
    if ref.read(model_path)["schema"]=="late-tail-v1":
        from research.pc_analytic_emulator.tail_model import survival, runtime
        shell_model=runtime.load(model_path)
        model=shell_model["spatial"]
    else:
        model=inference.load(model_path)
    _, records, design=ref.manifest_rows(manifest)
    matching=model["design_sha256"]==design
    if shell_model is not None:
        independent=shell_model.get("independent_scores",{}).get(split,{})
        matching = matching or (independent.get("design_sha256")==design and
                                independent.get("manifest_sha256")==ref.sha(manifest))
    if not matching or scored["design_sha256"]!=design:
        raise ValueError("Score report and model use different seed membership")
    records=[r for r in records if r["split"]==split]
    by_epoch={(r["seed"],r["redshift"]):r for r in scored["snapshots"]}
    if (set(by_epoch)!={(r["seed"],r["redshift"]) for r in records} or len(by_epoch)!=len(scored["snapshots"])
            or any(r["seed"] in model["training_seeds"] for r in records)):
        raise ValueError("Scoring split is incomplete or contains training realizations")
    rows=[]
    for record in records:
        seed,z=record["seed"],record["redshift"]
        original=by_epoch[(seed,z)]
        teacher_mass=original["candidate"]["teacher_xHI_mass"]
        if not 0.<teacher_mass<=.2:
            continue
        inp,base,truth=search.checked(record,model["incumbent"])
        ctx=inference.Context(model["incumbent"],inp,base,z,model["box_len"])
        pred=inference.predict(model,inp,base,redshift=z,box_len=ctx.box,context=ctx)
        if shell_model is not None:
            pred=survival.predict(shell_model,inp,base,z,ctx.box,original=pred)
        dx=ctx.box/model["dimension"]
        reference=Islands(truth,dx)
        row=dict(seed=seed,redshift=z,teacher_xHI_mass=teacher_mass,teacher=reference.summary())
        for name,prediction in (("frozen_v2",base),("incumbent",ctx.incumbent),("winner",pred)):
            field=Islands(prediction["xHI"],dx)
            differences=compare(reference,field)
            if name in ("frozen_v2","winner"):
                key="candidate" if name=="winner" else "baseline"
                if abs(differences["phase_disagreement"]-original[key]["phase_disagreement"])>1e-15:
                    raise ValueError("Regenerated mask differs from the original paired score")
            row[name]=dict(**field.summary(),vs_teacher=differences)
        rows.append(row)
    result=dict(split=split,scope="0 < mass-weighted teacher xHI <= 0.2; cells with xHI >= 0.5",
                connectivity=6,periodic=True,chord_weighting="Equal per maximal axial chord; full lines censored at L",
                box_len_cMpc=model["box_len"],dimension=model["dimension"],ranked_models=False,
                score_sha256=ref.sha(score_path),model_sha256=ref.sha(model_path),manifest_sha256=ref.sha(manifest),
                implementation_sha256=ref.sha(__file__),snapshots=rows,snapshot_count=len(rows),summary=summarize(rows))
    ref.write_json(output,result,immutable=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("manifest","model","score","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    evaluate(args.manifest,args.model,args.score,args.output)
