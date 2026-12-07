"""Finite 96-ray coeval transport and provenance for the target-resolution emulator."""
from pathlib import Path
import numpy as np
from research.pc_analytic.solver import solve
from research.pc_analytic_emulator import late_candidate as ref


def native_record(index, z):
    rows = [r for r in ref.read(index) if float(r['redshift']) == float(z)]
    if len(rows) != 1:
        raise ValueError(f'Expected a single native epoch at z={z:g} in {index}')
    row = rows[0].copy()
    for k in ('native', 'pc_teacher', 'emulator'):
        row[k] = (Path(index).parent / row[k]).resolve()
    return row


def native_and_v2(row):
    from research.pc_analytic.compare import validate_physics
    from research.pc_matched.workflow import opacity_parameters
    native_settings = ref.read(row['native'].with_name('native.json'))['identity']['inputs']
    validate_physics(native_settings)
    opts = native_settings['simulation_options']
    n_h = opacity_parameters({'inputs':native_settings},energy_ev=13.6)['hydrogen_density_z0_cm3']
    if int(opts['DIM']) != 384 or not np.isclose(n_h,2.06445302513783e-7,rtol=1.e-10,atol=0.):
        raise ValueError('The native density resolution or physical opacity differs from the calibrated transport')
    return ref.snapshot(row['native'], row['emulator'], z=float(row['redshift']),
                        n=128, box=256., expected_seed=int(row['seed']))


def paired_training(row, inputs):
    record = ref.read(row['emulator'].parent.parent/'paired_inputs.json')
    target = row['pc_teacher']
    if (ref.sha(target) != record['teacher_sha256'] or
            ref.sha(row['native']) != record['native_sha256']['source.npz'] or
            record['redshift'] != row['redshift'] or record['seed'] != row['seed']):
        raise ValueError('Changed teacher, redshift or native conditioning arrays')
    with np.load(target, allow_pickle=False) as fields:
        if any(not np.array_equal(fields[k], x) for k, x in inputs.items()):
            raise ValueError('Teacher and simulator use different native fields')
        field = fields['teacher_xHI']
        if field.shape != inputs['capacity'].shape or not np.isfinite(field).all() or field.min()<0. or field.max()>1.:
            raise ValueError('Invalid training neutral field')
        reserve = sum(fields[k].sum(dtype=np.longdouble)
                      for k in ('escaped_by_direction', 'remaining_photons','unemitted_source'))
    source, atoms = inputs['source'], inputs['capacity']
    emitted = source.sum(dtype=np.longdouble)
    err = abs(emitted - (atoms * (1.-field)).sum(dtype=np.longdouble) - reserve)
    if not np.isfinite(reserve) or reserve < 0. or err > 2.e-10*max(emitted, 1.e-300):
        raise ValueError('Training reference failed its independent photon budget')
    return field, float(reserve), record['initial_conditions_sha256']


def finite(inputs, redshift, doses, threads):
    """Return the native-grid coeval and independently transported unabsorbed inventory."""
    if doses not in (8, 16, 32) or threads < 1:
        raise ValueError('Use 8/16 reduced doses or 32 terminal doses and positive threads')
    source, atoms = inputs['source'], inputs['capacity']
    result = solve(source, atoms, box_len=256., redshift=float(redshift),
                   nH_mean_comoving_cm3=2.06445302513783e-7,
                   sigma_cm2=2.7173135802469135e-18, directions=96,
                   exposure_steps=doses, threads=threads, boundary='source_periodic_cube',
                   transport_mode='characteristic', exhaustion_tolerance=1.e-7, max_sweeps=40000)
    audit = result['audit']
    if not audit['complete'] or not audit['ledger_passed'] or audit['completed_exposure_batches'] != doses:
        raise RuntimeError('Finite transport did not complete with a closed photon budget')
    reserve = sum(result[k].sum(dtype=np.longdouble)
                  for k in ('escaped','remaining_radiation','unemitted_source'))
    xhii = result['ionized']/atoms
    if np.any((xhii<0.)|(xhii>1.)) or not np.isfinite(xhii).all():
        raise ArithmeticError('Finite transport produced an unphysical ionization field')
    return dict(xHI=1.-xhii, xHII=xhii, unabsorbed=float(reserve), audit=audit)
