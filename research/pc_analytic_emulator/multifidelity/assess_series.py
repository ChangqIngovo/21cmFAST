"""Measure the three 3-D fields on the same 35 coevals after a completed inference run."""
import argparse
import csv
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import rfftn
from research.pc_analytic_emulator import late_candidate as C
from .full_spectrum import grid
from .run_trajectory_series import index_rows, location


def shell_spectrum(field, density, box):
    n = len(field)
    flat, shell, weight, _ = grid(n, box)
    amplitude = rfftn(field * density, norm='ortho').ravel()[flat]
    modes = np.bincount(shell, weights=weight)
    power = (box/n)**3 * np.bincount(shell, weights=weight * abs(amplitude)**2) / modes
    coords = np.fft.fftfreq(n) * n
    radius = np.sqrt(coords[:, None, None]**2 + coords[None, :, None]**2 + np.arange(n//2+1)**2)
    k = 2 * np.pi/box * np.bincount(shell, weights=weight * radius.ravel()[flat]) / modes
    return modes.astype(int), k, power


def assess(index, output):
    summary = C.read(output/'summary.json')
    if not summary['complete'] or summary['index_sha256'] != C.sha(index):
        raise ValueError('The completed forecast does not match the requested coeval index')
    rows = index_rows(index)
    band_names = ('previous_physical_band', 'extended_half_nyquist', 'upper_half_to_nyquist')
    table, spectra = [], []
    for row in rows:
        z, seed = float(row['redshift']), int(row['seed'])
        native, old_v2, ref = (location(index, row[name]) for name in ('native', 'emulator', 'pc_teacher'))
        paired = C.read(old_v2.parent.parent/'paired_inputs.json')
        folder = output/f'z{z:g}'
        receipt = C.read(folder/'report.json')
        if (paired['teacher_sha256'] != C.sha(ref) or paired['native_sha256']['source.npz'] != C.sha(native)
                or paired['initial_conditions_sha256'] != summary['initial_conditions_sha256']
                or receipt['native_sha256'] != C.sha(native) or receipt['field_sha256'] != C.sha(folder/'fields.npz')
                or receipt['model_sha256'] != summary['model_sha256'] or receipt['redshift'] != z or receipt['seed'] != seed):
            raise ValueError(f'Inputs or saved fields have changed at z={z:g}')
        with np.load(ref, allow_pickle=False) as t, np.load(folder/'fields.npz', allow_pickle=False) as f:
            cap = f['capacity']
            if any(not np.array_equal(t[name], f[name]) for name in ('capacity','source','native_es_xHI')):
                raise ValueError('Teacher and prediction use different native fields')
            target = t['teacher_xHI']
            fields = {'native_es':f['native_es_xHI'], 'pc_teacher':target, 'emulator':f['xHI']}
        _, _, _, bins = grid(len(cap), summary['box_len_cMpc'])
        rho = cap / cap.mean()
        powers = {}
        for name, x in fields.items():
            if x.shape != cap.shape or not np.isfinite(x).all() or np.min(x)<0. or np.max(x)>1.:
                raise ValueError('Invalid saved neutral field')
            modes, k, powers[name] = shell_spectrum(x, rho, summary['box_len_cMpc'])
            phase, true_phase = x>=.5, target>=.5
            union = int(np.count_nonzero(phase|true_phase))
            table.append([seed,z,name,x.mean(),np.mean(rho*x),np.mean(abs(x-target)),np.mean(phase!=true_phase),
                          np.count_nonzero(phase&true_phase)/union if union else None,np.count_nonzero(x),
                          bool(np.any(x)==0),bool(np.any(target)==0)])
        for j,(b,shell) in enumerate(bins):
            teacher = powers['pc_teacher'][j]
            for name, power in powers.items():
                spectra.append([seed,z,band_names[b],shell,k[j],modes[j],name,power[j],
                                power[j]/teacher-1. if teacher>0. else None])
    with tempfile.TemporaryDirectory(dir=output) as directory:
        for name, header, records in (
            ('comparison.csv', ['seed','redshift','method','xHI_volume','xHI_mass','MAE','phase_disagreement','IoU_xHI_ge_0.5','neutral_cells','saturated','teacher_saturated'],table),
            ('spectra.csv',['seed','redshift','band','shell','k_cMpc_inverse','modes','method','P_B_cMpc3','signed_P_over_teacher_minus_one'],spectra),
        ):
            dest = Path(directory)/name
            with dest.open('w', newline='') as f:
                writer=csv.writer(f);writer.writerow(header);writer.writerows(records)
            dest.replace(output/name)
    print(f"{len(rows)} coevals, {len(spectra)//(3*len(rows))} shells per coeval, three paired fields")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    opt=parser.parse_args()
    assess(opt.index, opt.output)
