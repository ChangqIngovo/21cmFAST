"""Independent contracts for the native global UV-budget mode."""

import attrs
import numpy as np
import pytest

from py21cmfast.wrapper.inputs import InputParameters
from py21cmfast.wrapper.outputs import IonizedBox

pytestmark = pytest.mark.filterwarnings(
    "ignore:^USE_MCGS needs a non-trivial V_CB_MODEL:UserWarning"
)


@pytest.fixture
def qin20_inputs():
    return InputParameters.from_template(
        "Qin20",
        random_seed=1234,
        HII_DIM=8,
        DIM=24,
        HIRES_TO_LOWRES_FACTOR=None,
        BOX_LEN=200,
        N_THREADS=4,
        PHOTON_CONS_TYPE="no-photoncons",
    )


def test_global_budget_preserves_all_qin20_parameters(qin20_inputs):
    calibrated = qin20_inputs.evolve_input_structs(PHOTON_CONS_TYPE="global-budget")
    before = qin20_inputs.asdict(
        include_cosmo_tables="never", only_cstruct_params=False
    )
    after = calibrated.asdict(include_cosmo_tables="never", only_cstruct_params=False)
    assert after["astro_options"].pop("PHOTON_CONS_TYPE") == "global-budget"
    assert before["astro_options"].pop("PHOTON_CONS_TYPE") == "no-photoncons"
    assert before == after
    assert calibrated.matter_options.SOURCE_MODEL == "E-INTEGRAL"
    assert calibrated.astro_options.HII_FILTER == "sharp-k"
    assert calibrated.astro_options.USE_MCGS
    assert calibrated.astro_options.USE_TS_FLUCT
    assert calibrated.astro_options.RECOMB_MODEL == "inhomogeneous"
    assert calibrated.astro_options.USE_REIONIZATION_PHOTOHEATING_FEEDBACK
    assert calibrated.astro_params.R_BUBBLE_MAX == 50


def test_global_budget_is_a_distinct_cached_configuration(qin20_inputs):
    calibrated = qin20_inputs.evolve_input_structs(PHOTON_CONS_TYPE="global-budget")
    assert calibrated.astro_options != qin20_inputs.astro_options
    # Parameter identity must distinguish PC output from the native ES cache.
    assert calibrated != qin20_inputs
    assert hash(calibrated) != hash(qin20_inputs)
    assert calibrated.random_seed == qin20_inputs.random_seed
    assert calibrated.node_redshifts == qin20_inputs.node_redshifts


def test_global_budget_audit_fields_are_explicit(qin20_inputs):
    out = IonizedBox.new(inputs=qin20_inputs, redshift=8)
    required = {
        "pc_photons",
        "pc_ionized_atoms",
        "pc_recombinations",
        "pc_recombination_previous",
        "pc_remaining_photons",
        "pc_budget_residual",
        "pc_amplitude_low",
        "pc_amplitude_high",
        "pc_boundary_weight",
        "pc_count_tolerance",
        "pc_evaluations",
        "pc_status",
        "pc_ionized_atoms_total",
        "pc_xray_ionized_atoms",
        "pc_xray_baseline_roundoff",
    }
    registered = {field.name for field in attrs.fields(IonizedBox)}
    assert required <= registered
    assert out.pc_status == 0
    assert out.pc_evaluations == 0
    assert all(np.isfinite(getattr(out, name)) for name in required)


@pytest.mark.parametrize("escape_log10", [-400, -10, 0])
def test_native_global_budget_source_limits(qin20_inputs, escape_log10):
    """Exercise exact-zero, float32-small, and surplus budgets in native C.

    These isolated source-boundary tests deliberately disable thermal/recombination
    history; the separate paired validator retains the full Qin20 template.
    """
    from py21cmfast import run_coeval

    inputs = qin20_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="global-budget",
        USE_MCGS=False,
        USE_TS_FLUCT=False,
        RECOMB_MODEL="none",
        USE_REIONIZATION_PHOTOHEATING_FEEDBACK=False,
        F_ESC10_ACG=escape_log10,
        F_STAR10_ACG=0,
    ).clone(node_redshifts=())
    coeval = run_coeval(inputs=inputs, out_redshifts=8, write=False, regenerate=True)[0]
    box = coeval.ionized_box
    rho = 1 + coeval.perturbed_field.get("density").astype(np.longdouble)
    xhi = box.get("neutral_fraction").astype(np.longdouble)
    q = xhi.size * np.longdouble(box.nion_unconditional_acg)
    uv = np.sum(rho * (1 - xhi), dtype=np.longdouble)
    pending = np.longdouble(box.pc_remaining_photons)
    assert np.isfinite(xhi).all()
    assert np.all((xhi >= 0) & (xhi <= 1))
    assert pending >= 0
    assert abs(q - uv - pending) <= box.pc_count_tolerance + 1e-11
    if escape_log10 == -400:
        # The linear escape fraction underflows to exact zero, a valid source limit.
        assert q == 0
        assert uv == 0
        assert pending == 0
        assert np.all(xhi == 1)
        assert np.all(box.get("ionisation_rate_G12") == 0)
        assert np.all(box.get("z_reion") == -1)
    elif escape_log10 == -10:
        assert 0 < q / xhi.size < np.finfo(np.float32).eps
        assert box.pc_status == 3
        assert pending > box.pc_count_tolerance
    else:
        assert np.all(xhi == 0)
        assert box.pc_status == 2
        assert pending > 0
        assert np.all(box.get("ionisation_rate_G12") > 0)
        assert np.all(box.get("z_reion") == 8)


@pytest.fixture
def lagrangian_inputs(qin20_inputs):
    return qin20_inputs.evolve_input_structs(
        SOURCE_MODEL="L-INTEGRAL",
        PHOTON_CONS_TYPE="global-budget",
        USE_MCGS=False,
        USE_TS_FLUCT=False,
        RECOMB_MODEL="none",
        USE_REIONIZATION_PHOTOHEATING_FEEDBACK=False,
        BOX_LEN=50,
        R_BUBBLE_MAX=16.666666666666668,
        V_CB_MODEL="NONE",
    ).clone(node_redshifts=())


@pytest.mark.parametrize("mode", ["global-budget", "continuous-budget"])
@pytest.mark.parametrize("alpha", [-0.5, 0.5])
def test_lagrangian_ledger_uses_realized_escaped_photons(lagrangian_inputs, alpha, mode):
    from py21cmfast import run_coeval

    inputs = lagrangian_inputs.evolve_input_structs(
        ALPHA_ESC=alpha, F_ESC10_ACG=-1.22, PHOTON_CONS_TYPE=mode
    )
    coeval = run_coeval(inputs=inputs, out_redshifts=8, write=False, regenerate=True)[0]
    box = coeval.ionized_box
    source = coeval.emissivity_fields.get("n_ion").astype(np.longdouble)
    capacity = 1 + coeval.perturbed_field.get("density").astype(np.longdouble)
    xhi = box.get("neutral_fraction").astype(np.longdouble)
    photons = source.sum()
    ions = np.sum(capacity * (1 - xhi))
    assert photons > 0
    assert ((xhi >= 0) & (xhi <= 1)).all()
    np.testing.assert_allclose(box.pc_photons, photons, rtol=1e-13)
    np.testing.assert_allclose(box.nion_unconditional_acg, photons / source.size, rtol=1e-7)
    np.testing.assert_allclose(box.pc_ionized_atoms, ions, rtol=1e-12)
    assert box.pc_ionized_atoms <= photons + 1e-12 * photons
    assert box.pc_remaining_photons >= 0
    assert abs(photons - ions - box.pc_remaining_photons) < 1e-12 * photons
    assert abs(min(photons, capacity.sum()) - ions) <= box.pc_count_tolerance


@pytest.mark.parametrize(
    "setting",
    [
        {"USE_MCGS": True, "USE_TS_FLUCT": True, "RECOMB_MODEL": "inhomogeneous"},
        {"USE_TS_FLUCT": True},
        {"USE_REIONIZATION_PHOTOHEATING_FEEDBACK": True},
        {"RECOMB_MODEL": "inhomogeneous"},
    ],
)
def test_lagrangian_global_budget_validates_supported_physics(lagrangian_inputs, setting):
    with pytest.raises(ValueError, match="L-INTEGRAL global-budget"):
        lagrangian_inputs.evolve_input_structs(**setting)


def test_continuous_budget_rejects_eulerian_input(qin20_inputs):
    with pytest.raises(ValueError, match="continuous-budget requires L-INTEGRAL"):
        qin20_inputs.evolve_input_structs(PHOTON_CONS_TYPE="continuous-budget")


@pytest.mark.parametrize("maximum_radius", [1.0, 4.0])
def test_continuous_budget_recovers_local_supply_with_one_radius(lagrangian_inputs, maximum_radius):
    """With only the cell radius, feasible local counts already solve the projection."""
    from py21cmfast import run_coeval

    inputs = lagrangian_inputs.evolve_input_structs(
        PHOTON_CONS_TYPE="continuous-budget", R_BUBBLE_MAX=maximum_radius, POP2_ION=10.0
    )
    coeval = run_coeval(inputs=inputs, out_redshifts=8, write=False, regenerate=True)[0]
    source = coeval.emissivity_fields.get("n_ion").astype(float)
    capacity = 1 + coeval.perturbed_field.get("density").astype(float)
    supply = source / capacity
    assert 0 < supply.max() < 1
    expected = 1 - supply
    np.testing.assert_allclose(
        coeval.ionized_box.get("neutral_fraction"),
        expected,
        rtol=0,
        atol=np.finfo("f4").eps,
    )


def test_continuous_budget_rejects_discrete_crossing_output(lagrangian_inputs):
    with pytest.raises(ValueError, match="crossing radius"):
        lagrangian_inputs.evolve_input_structs(
            PHOTON_CONS_TYPE="continuous-budget", STORE_ES_RADIUS=True
        )
