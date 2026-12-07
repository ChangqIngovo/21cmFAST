// Re-write of find_HII_bubbles.c for being accessible within the MCMC
#include "IonisationBox.h"

#include <complex.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <fftw3.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_rng.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

#include "Constants.h"
#include "InitialConditions.h"
#include "InputParameters.h"
#include "OutputStructs.h"
#include "bubble_helper_progs.h"
#include "cexcept.h"
#include "cosmology.h"
#include "debugging.h"
#include "dft.h"
#include "exceptions.h"
#include "filtering.h"
#include "heating_helper_progs.h"
#include "hmf.h"
#include "indexing.h"
#include "interp_tables.h"
#include "logger.h"
#include "photoncons.h"
#include "recombinations.h"
#include "thermochem.h"

#define LOG10_MTURN_MAX ((double)(10))  // maximum mturn limit enforced on grids
#define HII_ROUND_ERR (1e-5)            // do not run excursion-set below this expected HII fraction

// Parameters for the ionisation box calculations
struct IonBoxConstants {
    // redshift constants
    double redshift;
    double stored_redshift;
    double prev_redshift;
    double growth_factor;
    double prev_growth_factor;
    double photoncons_adjustment_factor;
    double dz;
    double fabs_dtdz;

    // compound/alternate flags
    bool fix_mean;
    bool mass_dep_zeta;
    bool filter_recombinations;
    bool lagrangian_source_grids;
    bool need_mcgs_nion;
    int hii_filter;

    // astro parameters
    ScalingConstants scale_consts;
    double T_re;

    // astro calculated values
    double mfp_meandens;
    double gamma_prefactor;
    double nion_prefactor_acg;
    double nion_prefactor_mcg;

    double TK_nofluct;
    double adia_TK_term;

    // HMF limits
    double M_min;
    double lnMmin;
    double M_max_gl;
    double lnMmax_gl;
    double sigma_minmass;

    // dimensions
    double pixel_length;
    double pixel_mass;
};

// TODO: Something like these structs should also replace the globals in SpinTemperature.c

// TODO: consider the case of having Radiusspec as array of structs (current)
//   vs struct of arrays. The former allows you to pass a single struct into each function
//   without an index so they don't need to know about other radii.
//   The second is simpler to understand/work with in terms of allocation/scoping
struct RadiusSpec {
    // calculated and stored at the beginning
    double R;
    double M_max_R;
    double ln_M_max_R;
    double sigma_maxmass;
    int R_index;

    // calculated within the loop
    double nion_conditional_ave_acg;
    double nion_conditional_ave_mcg;
};

// this struct should hold all the pointers to grids which need to be filtered
struct FilteredGrids {
    // Always Used
    fftwf_complex *deltax_unfiltered, *deltax_filtered;

    // Used when TS_FLUCT==True
    fftwf_complex *xe_unfiltered, *xe_filtered;

    // Used when using recombination and CELL_RECOMB=False
    fftwf_complex *N_rec_unfiltered, *N_rec_filtered;

    // Used when USE_MCGS==True and SOURCE_MODEL=='E-INTEGRAL'
    fftwf_complex *prev_deltax_unfiltered, *prev_deltax_filtered;
    fftwf_complex *log10_mturn_acg_grid_unfiltered, *log10_mturn_acg_grid_filtered;
    fftwf_complex *log10_mturn_mcg_grid_unfiltered, *log10_mturn_mcg_grid_filtered;

    // Used when SOURCE_MODEL=='L-INTEGRAL'
    fftwf_complex *stars_unfiltered, *stars_filtered;
    fftwf_complex *sfr_unfiltered, *sfr_filtered;
};

/* Native ES global UV-budget calibration.  These routines retain the physical
 * source histories and cache the original scale statistics.  Only the ES
 * crossing amplitude is varied.  Count sums use the delivered float grids.
 */
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math")
#endif

struct PhotonBudgetState {
    float *neutral;
    float *gamma;
    float *mfp;
};

struct PhotonBudgetCache {
    size_t ncell;
    int nradius;
    int invalid;
    bool have_local;
    double *peak_supply;
    const float *raw_source;
    double *threshold;
    float *gamma;
    double *radius;
    double *local_nion;
    float *xray;
    float *current_mfp;
    struct PhotonBudgetState lower;
    struct PhotonBudgetState upper;
};

static void pc_free_cache(struct PhotonBudgetCache *pc) {
    if (!pc) return;
    free(pc->peak_supply);
    free(pc->threshold);
    free(pc->gamma);
    free(pc->radius);
    free(pc->local_nion);
    free(pc->xray);
    free(pc->current_mfp);
    free(pc->lower.neutral);
    free(pc->lower.gamma);
    free(pc->lower.mfp);
    free(pc->upper.neutral);
    free(pc->upper.gamma);
    free(pc->upper.mfp);
    free(pc);
}

static struct PhotonBudgetCache *pc_allocate_cache(int nradius, struct RadiusSpec *radii,
                                                   TsBox *spin_temp,
                                                   const float *continuous_source) {
    struct PhotonBudgetCache *pc = calloc(1, sizeof(*pc));
    if (!pc) Throw(MemoryAllocError);
    pc->ncell = (size_t)HII_TOT_NUM_PIXELS;
    pc->nradius = nradius;
    if (nradius <= 0 || pc->ncell > SIZE_MAX / (size_t)nradius / sizeof(double)) {
        pc_free_cache(pc);
        Throw(MemoryAllocError);
    }
    if (continuous_source) {
        /* One ES score per cell suffices for the H-only coeval closure. */
        pc->raw_source = continuous_source;
        pc->peak_supply = calloc(pc->ncell, sizeof(double));
        pc->xray = calloc(pc->ncell, sizeof(float));
        if (!pc->peak_supply || !pc->xray) {
            pc_free_cache(pc);
            Throw(MemoryAllocError);
        }
        return pc;
    }
    size_t entries = pc->ncell * (size_t)nradius;
    pc->threshold = malloc(entries * sizeof(double));
    pc->gamma = calloc(entries, sizeof(float));
    pc->radius = malloc((size_t)nradius * sizeof(double));
    pc->local_nion = calloc(pc->ncell, sizeof(double));
    pc->xray = calloc(pc->ncell, sizeof(float));
    pc->current_mfp = calloc(pc->ncell, sizeof(float));
    pc->lower.neutral = malloc(pc->ncell * sizeof(float));
    pc->lower.gamma = malloc(pc->ncell * sizeof(float));
    pc->lower.mfp = malloc(pc->ncell * sizeof(float));
    pc->upper.neutral = malloc(pc->ncell * sizeof(float));
    pc->upper.gamma = malloc(pc->ncell * sizeof(float));
    pc->upper.mfp = malloc(pc->ncell * sizeof(float));
    if (!pc->threshold || !pc->gamma || !pc->radius || !pc->local_nion || !pc->xray ||
        !pc->current_mfp || !pc->lower.neutral || !pc->lower.gamma || !pc->lower.mfp ||
        !pc->upper.neutral || !pc->upper.gamma || !pc->upper.mfp) {
        pc_free_cache(pc);
        Throw(MemoryAllocError);
    }
    for (size_t k = 0; k < entries; ++k) pc->threshold[k] = INFINITY;
    for (int r = 0; r < nradius; ++r) pc->radius[r] = radii[r].R;
    if (astro_options_global->USE_TS_FLUCT) {
        for (size_t j = 0; j < pc->ncell; ++j) {
            double xe = spin_temp->xray_ionised_fraction[j];
            if (!isfinite(xe) || xe < 0 || xe > 1) {
                pc_free_cache(pc);
                LOG_ERROR("global-budget requires finite X-ray fractions in [0,1]");
                Throw(ValueError);
            }
            pc->xray[j] = (float)xe;
        }
    }
    return pc;
}

static void pc_record_scale(struct PhotonBudgetCache *pc, size_t j, int r, double nion,
                            double rec, double xe, double gamma_prefactor) {
    double demand = (1. - xe) * (1. + rec);
    double gamma = pc->radius[r] * gamma_prefactor * nion;
    if (!isfinite(nion) || nion < 0 || !isfinite(demand) || demand < 0 ||
        !isfinite(gamma) || gamma < 0 || gamma > FLT_MAX) {
#pragma omp atomic write
        pc->invalid = 1;
        return;
    }
    size_t k = (size_t)r * pc->ncell + j;
    pc->threshold[k] = nion > 0 ? demand / nion : INFINITY;
    pc->gamma[k] = (float)gamma;
    if (r == 0) pc->local_nion[j] = nion;
}

static float pc_neutral_baseline(float xe) {
    /* A nearest-rounded 1-xe can invent UV photons at amplitude zero.  Round
     * towards neutrality instead; report the resulting X-ray encoding error. */
    double exact = 1. - (double)xe;
    float value = (float)exact;
    if ((double)value < exact) value = nextafterf(value, 1.f);
    return value;
}

static void pc_map_at_amplitude(struct PhotonBudgetCache *pc, double amplitude,
                                IonizedBox *box) {
#pragma omp parallel for num_threads(simulation_options_global->N_THREADS)
    for (size_t j = 0; j < pc->ncell; ++j) {
        double neutral = 1. - (double)pc->xray[j] - amplitude * pc->local_nion[j];
        float nh = (float)fmax(0., fmin(1., neutral));
        if (amplitude == 0.) nh = pc_neutral_baseline(pc->xray[j]);
        float gamma = 0.f;
        float mfp = 0.f;
        for (int r = pc->nradius; r--;) {
            size_t k = (size_t)r * pc->ncell + j;
            if (amplitude > pc->threshold[k]) {
                nh = 0.f;
                gamma = pc->gamma[k];
                mfp = (float)pc->radius[r];
                break;
            }
        }
        box->neutral_fraction[j] = nh;
        box->ionisation_rate_G12[j] = gamma;
        pc->current_mfp[j] = mfp;
    }
}

static void pc_save_state(struct PhotonBudgetCache *pc, IonizedBox *box,
                           struct PhotonBudgetState *state) {
    size_t bytes = pc->ncell * sizeof(float);
    memcpy(state->neutral, box->neutral_fraction, bytes);
    memcpy(state->gamma, box->ionisation_rate_G12, bytes);
    memcpy(state->mfp, pc->current_mfp, bytes);
}

static void pc_restore_state(struct PhotonBudgetCache *pc, IonizedBox *box,
                              const struct PhotonBudgetState *state) {
    size_t bytes = pc->ncell * sizeof(float);
    memcpy(box->neutral_fraction, state->neutral, bytes);
    memcpy(box->ionisation_rate_G12, state->gamma, bytes);
    memcpy(pc->current_mfp, state->mfp, bytes);
}

static void pc_mix_state(struct PhotonBudgetCache *pc, IonizedBox *box, double weight) {
#pragma omp parallel for num_threads(simulation_options_global->N_THREADS)
    for (size_t j = 0; j < pc->ncell; ++j) {
        box->neutral_fraction[j] = (float)((1. - weight) * pc->lower.neutral[j] +
                                          weight * pc->upper.neutral[j]);
        box->ionisation_rate_G12[j] = (float)((1. - weight) * pc->lower.gamma[j] +
                                             weight * pc->upper.gamma[j]);
        pc->current_mfp[j] = (float)((1. - weight) * pc->lower.mfp[j] +
                                      weight * pc->upper.mfp[j]);
    }
}

static double pc_evaluate_cost(struct PhotonBudgetCache *pc, IonizedBox *box,
                               IonizedBox *previous, PerturbedField *density,
                               struct IonBoxConstants *consts) {
    double uv = 0., rec = 0., total_ionized = 0., xray = 0.;
    double global_ionized = 0., global_gamma = 0.;
    int invalid = 0;
    bool inhom = astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS;
    bool hom = astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS;
#pragma omp parallel for reduction(+ : uv, rec, total_ionized, xray, global_ionized, global_gamma) reduction(| : invalid) num_threads(simulation_options_global->N_THREADS)
    for (size_t j = 0; j < pc->ncell; ++j) {
        double rho = 1. + (double)density->density[j];
        double ionized = 1. - (double)box->neutral_fraction[j];
        double gamma = box->ionisation_rate_G12[j];
        if (!isfinite(rho) || rho < 0 || !isfinite(ionized) || ionized < 0 || ionized > 1 ||
            !isfinite(gamma) || gamma < 0) {
            invalid = 1;
            continue;
        }
        total_ionized += rho * ionized;
        xray += rho * pc->xray[j];
        uv += rho * fmax(0., ionized - pc->xray[j]);
        if (inhom) {
            double old = previous->cumulative_recombinations[j];
            double z_eff = cbrt(rho) * (1. + consts->stored_redshift) - 1.;
            double increment = splined_recombination_rate_no_accel(z_eff, gamma) *
                               consts->fabs_dtdz * consts->dz * ionized;
            double updated = old + increment;
            if (!isfinite(old) || old < 0 || !isfinite(increment) || increment < 0 ||
                !isfinite(updated) || updated > FLT_MAX) {
                invalid = 1;
                continue;
            }
            /* Account for the exact state that will feed the next snapshot. */
            box->cumulative_recombinations[j] = (float)updated;
            rec += (double)box->cumulative_recombinations[j];
        } else if (hom) {
            global_ionized += ionized;
            global_gamma += gamma;
        }
    }
    if (hom && !invalid) {
        double old = previous->cumulative_recombinations[0];
        double increment = splined_recombination_rate_no_accel(
                               consts->stored_redshift, global_gamma / pc->ncell) *
                           consts->fabs_dtdz * consts->dz * global_ionized / pc->ncell;
        double updated = old + increment;
        if (!isfinite(old) || old < 0 || !isfinite(increment) || increment < 0 ||
            !isfinite(updated) || updated > FLT_MAX) invalid = 1;
        else {
            box->cumulative_recombinations[0] = (float)updated;
            rec = pc->ncell * (double)box->cumulative_recombinations[0];
        }
    }
    if (invalid || !isfinite(uv + rec)) {
        LOG_ERROR("global-budget encountered an invalid density, ionization, or recombination state");
        Throw(InfinityorNaNError);
    }
    box->pc_ionized_atoms = uv;
    box->pc_recombinations = rec;
    box->pc_ionized_atoms_total = total_ionized;
    box->pc_xray_ionized_atoms = xray;
    box->pc_xray_baseline_roundoff = total_ionized - uv - xray;
    ++box->pc_evaluations;
    return uv + rec;
}

static bool pc_all_ionized(struct PhotonBudgetCache *pc, IonizedBox *box,
                           PerturbedField *density) {
    for (size_t j = 0; j < pc->ncell; ++j)
        if (density->density[j] > -1.f && box->neutral_fraction[j] > 0.f) return false;
    return true;
}

static void pc_finalize_state(struct PhotonBudgetCache *pc, IonizedBox *box,
                              IonizedBox *previous, PerturbedField *density, TsBox *spin_temp,
                              struct IonBoxConstants *consts, double photons, double cost,
                              int status) {
    /* Never conceal an actual overspend by defining a clipped reservoir. */
    double rounding = 64. * DBL_EPSILON * fmax(1., photons);
    if (cost > photons + rounding) {
        LOG_ERROR("global-budget overspent photons: Q %.17g cost %.17g", photons, cost);
        Throw(PhotonConsError);
    }
    box->pc_remaining_photons = cost <= photons ? photons - cost : 0.;
    box->pc_budget_residual = photons - cost - box->pc_remaining_photons;
    box->pc_status = status;
#pragma omp parallel for num_threads(simulation_options_global->N_THREADS)
    for (size_t j = 0; j < pc->ncell; ++j) {
        /* A budget-funded local branch may saturate before crossing the ES
         * recombination barrier.  Its delivered fully ionized state still
         * starts UV reionization; an X-ray-only xe == 1 baseline does not. */
        bool fully_crossed = box->neutral_fraction[j] == 0.f && pc->xray[j] < 1.f;
        box->z_reion[j] = previous->z_reion[j] > 0.f ? previous->z_reion[j] :
                              (fully_crossed ? (float)consts->redshift : -1.f);
        if (!matter_options_global->MINIMIZE_MEMORY) {
            if (uses_recombination(astro_options_global->RECOMB_MODEL))
                box->mean_free_path[j] = pc->current_mfp[j];
            double uv = fmax(0., 1. - (double)box->neutral_fraction[j] - pc->xray[j]);
            double neutral_temperature = astro_options_global->USE_TS_FLUCT ?
                spin_temp->kinetic_temp_neutral[j] :
                consts->TK_nofluct * (1. + consts->adia_TK_term * density->density[j]);
            box->kinetic_temperature[j] = ComputePartiallyIonizedTemperature(
                neutral_temperature, fmax(0., 1. - uv), consts->T_re);
        }
    }
}

/* The Lagrangian n_ion grid is already in escaped photons per mean-density
 * cell. Its sum is the realized budget, before filtering or clipping. */
static double pc_count_lagrangian_photons(const EmissivityFields *fields) {
    if (!fields || !fields->n_ion) Throw(ValueError);
    long double count = 0.;
    for (size_t j = 0; j < (size_t)HII_TOT_NUM_PIXELS; ++j) {
        double s = fields->n_ion[j];
        if (!isfinite(s) || s < 0.) {
            LOG_ERROR("Invalid escaped-photon source at cell %zu: %.17g", j, s);
            Throw(ValueError);
        }
        count += s;
    }
    return (double)count;
}

/* Center-cell ES supply per atom for the H-only Lagrangian model. At R=0
 * the exact source array avoids round-tripping the unsmoothed field via FFT.
 * A vacuum cell carries no weight in the projection; its photons are still
 * counted in E and enter the positive-radius filters. */
static void pc_record_supply(struct PhotonBudgetCache *pc, size_t j, double rho, double source) {
    if (!isfinite(rho) || rho < 0. || !isfinite(source) || source < 0.) {
#pragma omp atomic write
        pc->invalid = 1;
    } else if (rho > 0.) {
        pc->peak_supply[j] = fmax(pc->peak_supply[j], source / rho);
    }
}

/* Keep the original ES radii and window functions. Single-precision FFT
 * roundoff in S_R can dominate a small yield perturbation in a dark cell
 * next to a bright emitter, even when the input/output grids are float32. */
static void pc_filter_supply(struct PhotonBudgetCache *pc, PerturbedField *density,
                             struct RadiusSpec *radii, struct IonBoxConstants *consts) {
    int dims[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                   HII_D_PARA};
    int threads = simulation_options_global->N_THREADS;
    int window = consts->hii_filter;
    if (window != FILTER_TOPHAT && window != FILTER_SHARP_K && window != FILTER_GAUSSIAN)
        Throw(ValueError);
    if (consts->M_min > radii[0].M_max_R) Throw(PhotonConsError);

    for (size_t j = 0; j < pc->ncell; ++j)
        pc_record_supply(pc, j, 1. + (double)density->density[j], pc->raw_source[j]);
    pc->have_local = true;
    if (pc->invalid) Throw(ValueError);
    if (pc->nradius == 1) return;

    size_t nk = (size_t)HII_KSPACE_NUM_PIXELS;
    fftw_complex *source_k = fftw_alloc_complex(nk), *density_k = fftw_alloc_complex(nk);
    fftw_complex *source_r = fftw_alloc_complex(nk), *density_r = fftw_alloc_complex(nk);
    double *wavenumber = malloc(nk * sizeof(double));
    fftw_plan forward = NULL, inverse = NULL;
    if (source_k && density_k && source_r && density_r && wavenumber && fftw_init_threads()) {
        fftw_plan_with_nthreads(threads);
        forward = fftw_plan_dft_r2c_3d(dims[0], dims[1], dims[2], (double *)source_k,
                                       source_k, FFTW_ESTIMATE);
        inverse = fftw_plan_dft_c2r_3d(dims[0], dims[1], dims[2], source_r,
                                       (double *)source_r, FFTW_ESTIMATE);
    }
    if (forward && inverse) {
        double dk = 2. * M_PI / simulation_options_global->BOX_LEN;
        double dk_los = dk / simulation_options_global->NON_CUBIC_FACTOR;
#pragma omp parallel for collapse(2) num_threads(threads)
        for (int x = 0; x < dims[0]; ++x) {
            for (int y = 0; y < dims[1]; ++y) {
                for (int z = 0; z < dims[2]; ++z) {
                    size_t j = grid_index_general(x, y, z, dims);
                    size_t k = grid_index_fftw_r(x, y, z, dims);
                    ((double *)source_k)[k] = fmin(pc->raw_source[j], 1e20);
                    ((double *)density_k)[k] = fmin(density->density[j], 1e6);
                }
                double kx = (x <= dims[0]/2 ? x : x - dims[0]) * dk;
                double ky = (y <= dims[1]/2 ? y : y - dims[1]) * dk;
                for (int z = 0; z <= dims[2]/2; ++z) {
                    double kz = z * dk_los;
                    wavenumber[grid_index_fftw_c(x, y, z, dims)] = sqrt(kx*kx + ky*ky + kz*kz);
                }
            }
        }
        fftw_execute_dft_r2c(forward, (double *)source_k, source_k);
        fftw_execute_dft_r2c(forward, (double *)density_k, density_k);
        double norm = 1. / pc->ncell;
        for (int r = 1; r < pc->nradius; ++r) {
#pragma omp parallel for num_threads(threads)
            for (size_t k = 0; k < nk; ++k) {
                double weight = norm * filter_function(wavenumber[k] * radii[r].R, window);
                source_r[k] = weight * source_k[k];
                density_r[k] = weight * density_k[k];
            }
            fftw_execute_dft_c2r(inverse, source_r, (double *)source_r);
            fftw_execute_dft_c2r(inverse, density_r, (double *)density_r);
#pragma omp parallel for collapse(2) num_threads(threads)
            for (int x = 0; x < dims[0]; ++x) {
                for (int y = 0; y < dims[1]; ++y) {
                    for (int z = 0; z < dims[2]; ++z) {
                        size_t k = grid_index_fftw_r(x, y, z, dims);
                        double rho = fmax(1. + ((double *)density_r)[k], FRACT_FLOAT_ERR);
                        double s = fmax(((double *)source_r)[k], 0.);
                        pc_record_supply(pc, grid_index_general(x, y, z, dims), rho, s);
                    }
                }
            }
        }
    }
    bool success = forward && inverse;
    if (forward) fftw_destroy_plan(forward);
    if (inverse) fftw_destroy_plan(inverse);
    fftw_free(source_k);
    fftw_free(density_k);
    fftw_free(source_r);
    fftw_free(density_r);
    free(wavenumber);
    if (!success) Throw(MemoryAllocError);
}

struct PhotonBudgetSample {
    double supply;
    double atoms;
};

static int pc_compare_supply(const void *left, const void *right) {
    double a = ((const struct PhotonBudgetSample *)left)->supply;
    double b = ((const struct PhotonBudgetSample *)right)->supply;
    return (a < b) - (a > b);
}

/* Choose a weighted quantile p so that the projected ionization fraction is
 * clip(q_j - p + a, 0, 1) for a single a in [0,1]. Even a very large source
 * contrast cannot remove a cell's unit-wide fractional interval by cancellation. */
static void pc_center_supply(struct PhotonBudgetCache *pc, PerturbedField *density,
                             double target) {
    struct PhotonBudgetSample *samples = calloc(pc->ncell, sizeof(*samples));
    if (!samples) Throw(MemoryAllocError);
    for (size_t j = 0; j < pc->ncell; ++j) {
        samples[j].supply = pc->peak_supply[j];
        samples[j].atoms = 1. + (double)density->density[j];
    }
    qsort(samples, pc->ncell, sizeof(*samples), pc_compare_supply);
    long double atoms = 0.;
    size_t i = 0;
    while (i + 1 < pc->ncell && atoms + samples[i].atoms < target) {
        atoms += samples[i].atoms;
        ++i;
    }
    double pivot = samples[i].supply;
    free(samples);
    for (size_t j = 0; j < pc->ncell; ++j)
        pc->peak_supply[j] = fmax(-1., fmin(1., pc->peak_supply[j] - pivot));
}

/* Count the map in its actual output precision. Tied scores may advance
 * together by one float ulp; select the affordable side of that interval. */
static double pc_projected_cost(struct PhotonBudgetCache *pc, PerturbedField *density,
                                double filling, float *output) {
    long double cost = 0.;
#pragma omp parallel for reduction(+ : cost) num_threads(simulation_options_global->N_THREADS)
    for (size_t j = 0; j < pc->ncell; ++j) {
        double rho = 1. + (double)density->density[j];
        float neutral = rho > 0. ?
            (float)fmax(0., fmin(1., (1. - filling) - pc->peak_supply[j])) : 1.f;
        cost += rho * (1. - (double)neutral);
        if (output) output[j] = neutral;
    }
    return (double)cost;
}

static void pc_project_budget(struct PhotonBudgetCache *pc, IonizedBox *box,
                              IonizedBox *previous, PerturbedField *density, TsBox *spin_temp,
                              struct IonBoxConstants *consts, double photons) {
    if (!pc->have_local || pc->invalid) Throw(PhotonConsError);
    long double atoms = 0.;
    for (size_t j = 0; j < pc->ncell; ++j)
        atoms += 1. + (double)density->density[j];

    box->pc_photons = photons;
    box->pc_count_tolerance = 8. * FLT_EPSILON * fmax(photons, DBL_MIN);
    memset(box->ionisation_rate_G12, 0, pc->ncell * sizeof(float));
    double cost;
    if (photons == 0. || photons >= (double)atoms) {
        for (size_t j = 0; j < pc->ncell; ++j)
            box->neutral_fraction[j] = photons > 0. && density->density[j] > -1.f ? 0.f : 1.f;
        cost = photons > 0. ? (double)atoms : 0.;
    } else {
        /* Unique minimizer of sum C_j (y_j - q_j)^2 subject to 0<=y<=1
         * and sum C_j y_j = photons, where q is the maximum ES supply.
         * At a=0 only cells strictly above the pivot consume photons; at
         * a=1 all cells at or above it saturate, even after float rounding. */
        pc_center_supply(pc, density, photons);
        double lo = 0., hi = 1.;
        for (int iter = 0; iter < 128; ++iter) {
            double mid = lo + .5 * (hi - lo);
            if (mid == lo || mid == hi) break;
            double trial = pc_projected_cost(pc, density, mid, NULL);
            ++box->pc_evaluations;
            if (trial <= photons) {
                lo = mid;
                if (photons - trial <= 16. * DBL_EPSILON * photons) break;
            } else hi = mid;
        }
        cost = pc_projected_cost(pc, density, lo, box->neutral_fraction);
    }
    ++box->pc_evaluations;
    box->pc_ionized_atoms = box->pc_ionized_atoms_total = cost;
    int status = photons > (double)atoms ? 2 :
                 (photons - cost <= box->pc_count_tolerance ? 1 : 3);
    pc_finalize_state(pc, box, previous, density, spin_temp, consts, photons, cost, status);
}

static void pc_calibrate(struct PhotonBudgetCache *pc, IonizedBox *box,
                          IonizedBox *previous, PerturbedField *density, TsBox *spin_temp,
                          struct IonBoxConstants *consts, double photons) {
    if (!pc->have_local || pc->invalid) {
        LOG_ERROR("global-budget did not obtain valid smallest-scale ES statistics");
        Throw(PhotonConsError);
    }
    if (!isfinite(photons) || photons < 0) Throw(PhotonConsError);
    box->pc_photons = photons;
    box->pc_evaluations = 0;
    box->pc_count_tolerance = 8. * FLT_EPSILON * fmax(photons, DBL_MIN);
    pc_map_at_amplitude(pc, 0., box);
    double low_cost = pc_evaluate_cost(pc, box, previous, density, consts);
    box->pc_recombination_previous = box->pc_recombinations;
    if (low_cost > photons + 64. * DBL_EPSILON * fmax(1., photons)) {
        LOG_ERROR("global-budget source budget is below already incurred recombinations: Q %.17g Rprev %.17g", photons, low_cost);
        Throw(PhotonConsError);
    }
    double low_a = 0., high_a = 1., high_cost;
    pc_save_state(pc, box, &pc->lower);
    if (photons - low_cost <= box->pc_count_tolerance) {
        box->pc_amplitude_low = box->pc_amplitude_high = 0.;
        box->pc_boundary_weight = 0.;
        pc_finalize_state(pc, box, previous, density, spin_temp, consts, photons, low_cost, 1);
        return;
    }
    /* Search for a SIGN bracket, not a monotonicity theorem for the nonlinear
     * recombination cost.  The first bracket reached from amplitude one fixes
     * the branch when several solutions exist. */
    for (;;) {
        pc_map_at_amplitude(pc, high_a, box);
        high_cost = pc_evaluate_cost(pc, box, previous, density, consts);
        if (high_cost >= photons) {
            pc_save_state(pc, box, &pc->upper);
            break;
        }
        low_a = high_a;
        low_cost = high_cost;
        pc_save_state(pc, box, &pc->lower);
        if (photons - low_cost <= box->pc_count_tolerance ||
            pc_all_ionized(pc, box, density) || high_a >= 1099511627776.) {
            int status = photons - low_cost <= box->pc_count_tolerance ? 1 :
                             (pc_all_ionized(pc, box, density) ? 2 : 3);
            box->pc_amplitude_low = box->pc_amplitude_high = high_a;
            box->pc_boundary_weight = 0.;
            pc_finalize_state(pc, box, previous, density, spin_temp, consts, photons, low_cost, status);
            return;
        }
        high_a *= 2.;
    }
    /* Native thresholds are stored in double, but the physical source grids
     * and delivered state are float32.  No repeated FFTs enter this search. */
    for (int iteration = 0; iteration < 80; ++iteration) {
        if (photons - low_cost <= box->pc_count_tolerance) break;
        if (high_a - low_a <= 8. * FLT_EPSILON * fmax(high_a, DBL_MIN)) break;
        double mid = low_a + .5 * (high_a - low_a);
        if (mid == low_a || mid == high_a) break;
        pc_map_at_amplitude(pc, mid, box);
        double cost = pc_evaluate_cost(pc, box, previous, density, consts);
        if (cost <= photons) {
            low_a = mid;
            low_cost = cost;
            pc_save_state(pc, box, &pc->lower);
        } else {
            high_a = mid;
            high_cost = cost;
            pc_save_state(pc, box, &pc->upper);
        }
    }
    box->pc_amplitude_low = low_a;
    box->pc_amplitude_high = high_a;
    double lo = 0., hi = 1.;
    double chosen_weight = 0.;
    if (photons - low_cost > box->pc_count_tolerance) {
        /* Fractional boundary closure.  Mix xHI/Gamma, then recompute current
         * recombinations from THAT SAME delivered state.  Never mix endpoint
         * recombination counts independently of the rate equation.  The native
         * Gamma cutoff and float32 states leave small unattainable intervals;
         * those photons remain explicitly unabsorbed (status 3). */
        for (int iteration = 0; iteration < 80; ++iteration) {
            double mid = lo + .5 * (hi - lo);
            if (mid == lo || mid == hi) break;
            pc_mix_state(pc, box, mid);
            double cost = pc_evaluate_cost(pc, box, previous, density, consts);
            if (cost <= photons) {
                lo = mid;
                chosen_weight = mid;
                low_cost = cost;
                if (photons - cost <= box->pc_count_tolerance) break;
            } else hi = mid;
        }
    }
    if (chosen_weight > 0.) pc_mix_state(pc, box, chosen_weight);
    else pc_restore_state(pc, box, &pc->lower);
    double final_cost = pc_evaluate_cost(pc, box, previous, density, consts);
    box->pc_boundary_weight = chosen_weight;
    int status = photons - final_cost <= box->pc_count_tolerance ? 1 : 3;
    pc_finalize_state(pc, box, previous, density, spin_temp, consts, photons, final_cost, status);
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

void set_ionbox_constants(double redshift, double prev_redshift, struct IonBoxConstants *consts) {
    consts->redshift = redshift;
    consts->prev_redshift = prev_redshift;
    // defaults for no photoncons
    consts->stored_redshift = redshift;
    consts->photoncons_adjustment_factor = 1.;

    // dz is only used if inhomo_reco
    // On the first step we assume a dz determined by ZPRIME_STEP_FACTOR
    if (prev_redshift < 1)
        consts->dz = (1. + redshift) * (simulation_options_global->ZPRIME_STEP_FACTOR - 1.);
    else
        consts->dz = prev_redshift - redshift;

    ScalingConstants sc;
    set_scaling_constants(redshift, &sc, true);
    consts->scale_consts = sc;

    // recombination_rate returns in units (1e15s)^-1
    consts->fabs_dtdz = fabs(dtdz(redshift)) / 1e15;
    consts->growth_factor = sc.growth_factor;
    consts->prev_growth_factor = dicke(prev_redshift);

    // whether to fix *integrated* (not sampled) galaxy properties to the expected mean
    //   constant for now, to be a flag later
    consts->mass_dep_zeta = source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL);
    consts->lagrangian_source_grids =
        source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL);
    consts->fix_mean = !consts->lagrangian_source_grids;  // for now, opposite of above
    consts->need_mcgs_nion = !consts->lagrangian_source_grids && astro_options_global->USE_MCGS;
    consts->filter_recombinations = uses_recombination(astro_options_global->RECOMB_MODEL) &&
                                    !astro_options_global->CELL_RECOMB;

    consts->hii_filter = astro_options_global->HII_FILTER;
    consts->T_re = astro_params_global->T_RE;

    // MFP USED FOR THE EXPNENTIAL FILTER
    // Yuxiang's evolving Rmax for MFP in ionised regions fit from Songaila+2010
    //  if(astro_options_global->USE_EXP_FILTER){
    //      if (redshift > 6)
    //          consts->mfp_meandens = 25.483241248322766 / cosmo_params_global->hlittle;
    //      else
    //          consts->mfp_meandens = 112 / cosmo_params_global->hlittle * pow( (1.+redshift) / 5.
    //          , -4.4);
    //      LOG_DEBUG("Set mfp = %.4e",consts->mfp_meandens);
    //  }
    // Constant MFP
    consts->mfp_meandens = 25.483241248322766 / cosmo_params_global->hlittle;

    // set the nion prefactors (to retrieve the "collapsed fraction")
    consts->nion_prefactor_acg = consts->mass_dep_zeta
                                     ? sc.fstar_10_acg * sc.fesc_10_acg * sc.pop2_ion
                                     : astro_params_global->HII_EFF_FACTOR;
    consts->nion_prefactor_mcg = sc.fstar_7_mcg * sc.fesc_7_mcg * sc.pop3_ion;

    // set the minimum source mass
    consts->M_min = minimum_source_mass(redshift, false);
    consts->lnMmin = log(consts->M_min);
    consts->lnMmax_gl = log(M_MAX_INTEGRAL);
    consts->sigma_minmass = sigma_z0(consts->M_min);

    // global TK and adiabatic terms for temperature without the Ts Calculation
    // final temperature = TK * (1+cT_ad*delta)
    if (!astro_options_global->USE_TS_FLUCT) {
        consts->TK_nofluct = T_RECFAST(redshift, 0);
        // finding the adiabatic index at the initial redshift from 2302.08506 to fix adiabatic
        // fluctuations.
        consts->adia_TK_term = cT_approx(redshift);
    }
    consts->pixel_length =
        simulation_options_global->BOX_LEN / (double)simulation_options_global->HII_DIM;
    consts->pixel_mass = cosmo_params_global->OMm * RHOcrit * pow(consts->pixel_length, 3);

    consts->gamma_prefactor = pow(1 + redshift, 2) * physconst.cm_per_Mpc * physconst.sigma_HI *
                              astro_params_global->ALPHA_UVB /
                              (astro_params_global->ALPHA_UVB + 2.75) * N_b0 / 1.0e-12;
    if (consts->lagrangian_source_grids)
        consts->gamma_prefactor /= RHOcrit * cosmo_params_global->OMb;
    else if (source_model_is_mass_dependent(matter_options_global->SOURCE_MODEL))
        consts->gamma_prefactor = consts->gamma_prefactor / (sc.sfr_timescale);
    else {
        // TODO: The usage of t_STAR in the mass-independent source model seems inconsistent,
        // especially with how we compute the SFRD in EmissivityFields.c.
        consts->gamma_prefactor =
            consts->gamma_prefactor / astro_params_global->t_STAR / t_hubble(redshift);
    }

    LOG_SUPER_DEBUG("Gamma Prefactor %.3e", consts->gamma_prefactor);
}

void allocate_fftw_grids(struct FilteredGrids **fg_struct) {
    *fg_struct = malloc(sizeof(**fg_struct));

    (*fg_struct)->deltax_unfiltered =
        (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    (*fg_struct)->deltax_filtered =
        (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

    if (source_model_uses_eulerian_grids(matter_options_global->SOURCE_MODEL)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            (*fg_struct)->log10_mturn_acg_grid_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->log10_mturn_acg_grid_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
        if (astro_options_global->USE_MCGS) {
            (*fg_struct)->prev_deltax_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->prev_deltax_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

            (*fg_struct)->log10_mturn_mcg_grid_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->log10_mturn_mcg_grid_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }

    if (astro_options_global->USE_TS_FLUCT) {
        (*fg_struct)->xe_unfiltered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        (*fg_struct)->xe_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }

    if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
        !astro_options_global->CELL_RECOMB) {
        (*fg_struct)->N_rec_unfiltered = (fftwf_complex *)fftwf_malloc(
            sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);  // cumulative number of recombinations
        (*fg_struct)->N_rec_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }

    if (source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL)) {
        (*fg_struct)->stars_unfiltered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        (*fg_struct)->stars_filtered =
            (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);

        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            (*fg_struct)->sfr_unfiltered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            (*fg_struct)->sfr_filtered =
                (fftwf_complex *)fftwf_malloc(sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }
    // TODO: check for null pointers and throw errors
}

void free_fftw_grids(struct FilteredGrids *fg_struct) {
    fftwf_free(fg_struct->deltax_unfiltered);
    fftwf_free(fg_struct->deltax_filtered);

    if (source_model_uses_eulerian_grids(matter_options_global->SOURCE_MODEL)) {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            fftwf_free(fg_struct->log10_mturn_acg_grid_unfiltered);
            fftwf_free(fg_struct->log10_mturn_acg_grid_filtered);
        }
        if (astro_options_global->USE_MCGS) {
            fftwf_free(fg_struct->prev_deltax_unfiltered);
            fftwf_free(fg_struct->prev_deltax_filtered);

            fftwf_free(fg_struct->log10_mturn_mcg_grid_unfiltered);
            fftwf_free(fg_struct->log10_mturn_mcg_grid_filtered);
        }
    }
    if (astro_options_global->USE_TS_FLUCT) {
        fftwf_free(fg_struct->xe_unfiltered);
        fftwf_free(fg_struct->xe_filtered);
    }
    if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
        !astro_options_global->CELL_RECOMB) {
        fftwf_free(fg_struct->N_rec_unfiltered);
        fftwf_free(fg_struct->N_rec_filtered);
    }

    if (source_model_uses_lagrangian_grids(matter_options_global->SOURCE_MODEL)) {
        fftwf_free(fg_struct->stars_unfiltered);
        fftwf_free(fg_struct->stars_filtered);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            fftwf_free(fg_struct->sfr_unfiltered);
            fftwf_free(fg_struct->sfr_filtered);
        }
    }

    free(fg_struct);
}

// fill fftwf boxes, do the r2c transform and normalise
// TODO: check for some invalid limit values to skip the clipping step
void prepare_box_for_filtering(float *input_box, fftwf_complex *output_c_box, double const_factor,
                               double limit_min, double limit_max) {
    int i, j, k;
    index_huge ct;
    // NOTE: Meraxes just applies a pointer cast box = (fftwf_complex *) input. Figure out why this
    // works. They pad the input by a factor of 2 to cover the complex part, but from the type I
    // thought it would be stored [(r,c),(r,c)...] Not [(r,r,r,r....),(c,c,c....)] so the alignment
    // should be wrong
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel private(i, j, k) num_threads(simulation_options_global -> N_THREADS)
    {
        index_huge index, index_f;
        double curr_cell;
#pragma omp for collapse(3)
        for (i = 0; i < box_dim[0]; i++) {
            for (j = 0; j < box_dim[1]; j++) {
                for (k = 0; k < box_dim[2]; k++) {
                    index = grid_index_general(i, j, k, box_dim);
                    index_f = grid_index_fftw_r(i, j, k, box_dim);
                    curr_cell = input_box[index] * const_factor;
                    // clipping
                    *((float *)output_c_box + index_f) =
                        fmax(fmin(curr_cell, limit_max), limit_min);
                }
            }
        }
    }
    // Transform unfiltered box to k-space to prepare for filtering
    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                 HII_D_PARA, simulation_options_global->N_THREADS, output_c_box);

// divide by pixel number in preparation for later inverse transform
#pragma omp parallel for private(ct) num_threads(simulation_options_global->N_THREADS)
    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
        output_c_box[ct] /= (float)HII_TOT_NUM_PIXELS;
    }
}

// Populating a previous box which has the required fields for the first snapshot:
//  Since the values of all arrays should be passed in as zero, we only assign special
//  first snapshot values here
void setup_first_z_prevbox(IonizedBox *previous_ionize_box, PerturbedField *previous_perturb,
                           int n_radii) {
    LOG_DEBUG("first redshift, do some initialization");
    int i, j, k;
    index_huge ct;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

// z_reion is used in all cases
#pragma omp parallel shared(previous_ionize_box) private(i, j, k, ct) \
    num_threads(simulation_options_global -> N_THREADS)
    {
#pragma omp for
        for (i = 0; i < simulation_options_global->HII_DIM; i++) {
            for (j = 0; j < simulation_options_global->HII_DIM; j++) {
                for (k = 0; k < HII_D_PARA; k++) {
                    ct = grid_index_general(i, j, k, box_dim);
                    previous_ionize_box->z_reion[ct] = -1.0;
                }
            }
        }
    }

    // previous Gamma12 is used for reionisation feedback when USE_MCGS
    // previous delta and Nion are used for the trapezoidal integral when USE_MCGS=True
    if (astro_options_global->USE_MCGS) {
        previous_ionize_box->nion_unconditional_acg = 0.0;
        previous_ionize_box->nion_unconditional_mcg = 0.0;
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                previous_perturb->density[ct] = -1.5;  // Makes Nion == 0.
            }
        }
    }
}

// TODO: This functions is almost identical to get_log10_turnovers in EmissivityFields.c
// (the main difference is that here we work with arrays with FFT padding).
// It would be nice to merge them into a single function
void calculate_mcrit_boxes(IonizedBox *prev_ionbox, TsBox *spin_temp, InitialConditions *ini_boxes,
                           struct IonBoxConstants *consts, fftwf_complex *log10_mturn_acg_grid,
                           fftwf_complex *log10_mturn_mcg_grid, double *log10_mturn_acg_avg_out,
                           double *log10_mturn_mcg_avg_out) {
    double log10_mturn_mcg_avg = 0., log10_mturn_acg_avg = 0.;
    // If we either use mini-halos or reionization feedback, we need to compute the local
    // fluctuating turnover mass at every cell. The mean of the log10 of these turnover mass
    // fields is then computed from averaging over the box
    if (astro_options_global->USE_MCGS ||
        astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                          HII_D_PARA};

#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
        {
            int x, y, z;
            index_huge index, index_f;
            float J21_val = 0., Gamma12_val = 0., zre_val = 0.;
            float curr_vcb = consts->scale_consts.vcb_const;
            float M_turn_acg;
            float M_turn_mcg;

#pragma omp for reduction(+ : log10_mturn_acg_avg, log10_mturn_mcg_avg)
            for (x = 0; x < box_dim[0]; x++) {
                for (y = 0; y < box_dim[1]; y++) {
                    for (z = 0; z < box_dim[2]; z++) {
                        index = grid_index_general(x, y, z, box_dim);
                        index_f = grid_index_fftw_r(x, y, z, box_dim);
                        if (matter_options_global->V_CB_MODEL == V_CB_MODEL_FLUCTS &&
                            astro_options_global->USE_MCGS) {
                            curr_vcb = ini_boxes->lowres_vcb[index];
                        }
                        if (consts->redshift < simulation_options_global->Z_HEAT_MAX) {
                            if (astro_options_global->USE_MCGS) {
                                J21_val = spin_temp->J_21_LW[index];
                            }
                            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                                Gamma12_val = prev_ionbox->ionisation_rate_G12[index];
                                zre_val = prev_ionbox->z_reion[index];
                            }
                        }

                        compute_mturns_inhomogeneous(
                            consts->redshift, consts->scale_consts.mturn_acg_homogeneous, J21_val,
                            curr_vcb, Gamma12_val, zre_val, &M_turn_acg, &M_turn_mcg);

                        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                            *((float *)log10_mturn_acg_grid + index_f) = log10(M_turn_acg);
                            log10_mturn_acg_avg += log10(M_turn_acg);
                        }
                        if (astro_options_global->USE_MCGS) {
                            *((float *)log10_mturn_mcg_grid + index_f) = log10(M_turn_mcg);
                            log10_mturn_mcg_avg += log10(M_turn_mcg);
                        }
                    }
                }
            }
        }
    }
    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        *log10_mturn_acg_avg_out = log10_mturn_acg_avg / HII_TOT_NUM_PIXELS;
    } else {
        *log10_mturn_acg_avg_out = log10(consts->scale_consts.mturn_acg_homogeneous);
    }
    if (astro_options_global->USE_MCGS) {
        *log10_mturn_mcg_avg_out = log10_mturn_mcg_avg / HII_TOT_NUM_PIXELS;
    } else {
        *log10_mturn_mcg_avg_out = 0.;  // dummy value for the USE_MCGS = false branch
    }
}

// Determine the normalisation for the excursion set algorithm
// When USE_MCGS==True, we do a trapezoidal integration, where we take
// N_ion = N_ion(z_current,Mturn_current) - N_ion(z_previous,Mturn_current) +
// N_ion(z_previous,Mturn_previous) all mturns are average log10 over the the `limit` outputs are
// set to the total value at the maximum redshift and current turnover, these form a lower limit on
// any grid cell
void set_unconditional_nion(struct IonBoxConstants *c, IonizedBox *prev_box, IonizedBox *curr_box,
                            double mturn_acg, double mturn_mcg, double *nion_limit_acg,
                            double *nion_limit_mcg) {
    double nion_curr_acg = 0., nion_prev_acg = 0., nion_curr_mcg = 0., nion_prev_mcg = 0.;
    ScalingConstants *sc_ptr = &(c->scale_consts);
    nion_curr_acg = nion_unconditional_acg(c->redshift, c->lnMmin, c->lnMmax_gl, mturn_acg, sc_ptr);
    *nion_limit_acg = nion_unconditional_acg(simulation_options_global->Z_HEAT_MAX, c->lnMmin,
                                             c->lnMmax_gl, mturn_acg, sc_ptr);

    if (astro_options_global->USE_MCGS) {
        if (prev_box->nion_unconditional_acg < 1e-4) {
            // we don't have enough ionising radiation in the previous snapshot, just take the
            // current value
            curr_box->nion_unconditional_acg = nion_curr_acg;
        } else {
            nion_prev_acg = nion_unconditional_acg(c->prev_redshift, c->lnMmin, c->lnMmax_gl,
                                                   mturn_acg, sc_ptr);
            curr_box->nion_unconditional_acg =
                prev_box->nion_unconditional_acg + nion_curr_acg - nion_prev_acg;
        }
        nion_curr_mcg = nion_unconditional_mcg(c->redshift, c->lnMmin, c->lnMmax_gl, mturn_acg,
                                               mturn_mcg, sc_ptr);
        if (prev_box->nion_unconditional_mcg < 1e-4) {
            curr_box->nion_unconditional_mcg = nion_curr_mcg;
        } else {
            nion_prev_mcg = nion_unconditional_mcg(c->prev_redshift, c->lnMmin, c->lnMmax_gl,
                                                   mturn_acg, mturn_mcg, sc_ptr);
            curr_box->nion_unconditional_mcg =
                prev_box->nion_unconditional_mcg + nion_curr_mcg - nion_prev_mcg;
        }
        *nion_limit_mcg = nion_unconditional_mcg(simulation_options_global->Z_HEAT_MAX, c->lnMmin,
                                                 c->lnMmax_gl, mturn_acg, mturn_mcg, sc_ptr);
    } else {
        curr_box->nion_unconditional_acg = nion_curr_acg;
        curr_box->nion_unconditional_mcg = 0.;
    }

    if (isfinite(curr_box->nion_unconditional_acg) == 0 || curr_box->nion_unconditional_acg < 0) {
        LOG_ERROR("Unconditional N_ion is invalid");
        LOG_ERROR("prev box %g prev intgrl %g curr intrgl %g --> %g",
                  prev_box->nion_unconditional_acg, nion_prev_acg, nion_curr_acg,
                  curr_box->nion_unconditional_acg);
        Throw(InfinityorNaNError);
    }
    LOG_SUPER_DEBUG("excursion set normalisation, nion_unconditional_acg: %e",
                    curr_box->nion_unconditional_acg);

    if (astro_options_global->USE_MCGS) {
        if (isfinite(curr_box->nion_unconditional_mcg) == 0 ||
            curr_box->nion_unconditional_mcg < 0) {
            LOG_ERROR("Unconditional N_ion is invalid");
            LOG_ERROR("prev box %g prev intgrl %g curr intrgl %g --> %g",
                      prev_box->nion_unconditional_mcg, nion_prev_mcg, nion_curr_mcg,
                      curr_box->nion_unconditional_mcg);
            Throw(InfinityorNaNError);
        }
        LOG_SUPER_DEBUG("excursion set normalisation, nion_unconditional_mcg: %e",
                        curr_box->nion_unconditional_mcg);
    }
}

double set_fully_neutral_box(IonizedBox *box, TsBox *spin_temp, PerturbedField *perturbed_field,
                             struct IonBoxConstants *consts) {
    double global_xH = 0.;
    index_huge ct;
    if (astro_options_global->USE_TS_FLUCT) {
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for reduction(+ : global_xH)
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->neutral_fraction[ct] =
                    1. - spin_temp->xray_ionised_fraction[ct];  // convert from x_e to xH
                global_xH += box->neutral_fraction[ct];
                if (!matter_options_global->MINIMIZE_MEMORY) {
                    box->kinetic_temperature[ct] = spin_temp->kinetic_temp_neutral[ct];
                }
            }
        }
        global_xH /= (double)HII_TOT_NUM_PIXELS;
    } else {
        global_xH = 1. - xion_RECFAST(consts->redshift, 0);
#pragma omp parallel private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->neutral_fraction[ct] = global_xH;
                if (!matter_options_global->MINIMIZE_MEMORY) {
                    box->kinetic_temperature[ct] =
                        consts->TK_nofluct *
                        (1.0 + consts->adia_TK_term * perturbed_field->density[ct]);
                }
            }
        }
    }
    return global_xH;
}

// TODO: SPEED TEST THE FOLLOWING ORDERS:
//  (copy,copy,copy....) (filter,filter,filter,...) (transform,transform,...)
//  (copy,filter,transform), (copy,filter,transform), (copy,filter,transform)...
//   if the first is faster, consider reordering prepare_filter_grids() in the same way
//   if the second is faster, make a function to do this for one grid
void copy_filter_transform(struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                           struct RadiusSpec rspec) {
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

    memcpy(fg_struct->deltax_filtered, fg_struct->deltax_unfiltered,
           sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    if (astro_options_global->USE_TS_FLUCT) {
        memcpy(fg_struct->xe_filtered, fg_struct->xe_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }
    if (consts->filter_recombinations) {
        memcpy(fg_struct->N_rec_filtered, fg_struct->N_rec_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
    }
    if (consts->lagrangian_source_grids) {
        memcpy(fg_struct->stars_filtered, fg_struct->stars_unfiltered,
               sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            memcpy(fg_struct->sfr_filtered, fg_struct->sfr_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    } else {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            memcpy(fg_struct->log10_mturn_acg_grid_filtered,
                   fg_struct->log10_mturn_acg_grid_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
        if (astro_options_global->USE_MCGS) {
            memcpy(fg_struct->prev_deltax_filtered, fg_struct->prev_deltax_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
            memcpy(fg_struct->log10_mturn_mcg_grid_filtered,
                   fg_struct->log10_mturn_mcg_grid_unfiltered,
                   sizeof(fftwf_complex) * HII_KSPACE_NUM_PIXELS);
        }
    }

    if (rspec.R_index > 0) {
        double R = rspec.R;
        filter_box(fg_struct->deltax_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        if (astro_options_global->USE_TS_FLUCT) {
            filter_box(fg_struct->xe_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        }
        if (consts->filter_recombinations) {
            filter_box(fg_struct->N_rec_filtered, box_dim, consts->hii_filter, R, 0., 0.);
        }
        if (consts->lagrangian_source_grids) {
            int filter_hf =
                astro_options_global->USE_EXP_FILTER ? FILTER_EXP_MFP : consts->hii_filter;
            filter_box(fg_struct->stars_filtered, box_dim, filter_hf, R, consts->mfp_meandens, 0.);
            if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                filter_box(fg_struct->sfr_filtered, box_dim, filter_hf, R, consts->mfp_meandens,
                           0.);
            }
        } else {
            if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                filter_box(fg_struct->log10_mturn_acg_grid_filtered, box_dim, consts->hii_filter, R,
                           0., 0.);
            }
            if (astro_options_global->USE_MCGS) {
                filter_box(fg_struct->prev_deltax_filtered, box_dim, consts->hii_filter, R, 0., 0.);
                filter_box(fg_struct->log10_mturn_mcg_grid_filtered, box_dim, consts->hii_filter, R,
                           0., 0.);
            }
        }
    }

    // Perform FFTs
    dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                 HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->deltax_filtered);
    if (consts->lagrangian_source_grids) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->stars_filtered);
        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->sfr_filtered);
        }
    } else {
        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->log10_mturn_acg_grid_filtered);
        }
        if (astro_options_global->USE_MCGS) {
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->prev_deltax_filtered);
            dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                         HII_D_PARA, simulation_options_global->N_THREADS,
                         fg_struct->log10_mturn_mcg_grid_filtered);
        }
    }
    if (astro_options_global->USE_TS_FLUCT) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->xe_filtered);
    }
    if (consts->filter_recombinations) {
        dft_c2r_cube(matter_options_global->USE_FFTW_WISDOM, simulation_options_global->HII_DIM,
                     HII_D_PARA, simulation_options_global->N_THREADS, fg_struct->N_rec_filtered);
    }
}

// After filtering the grids, we need to clip them to physical values and take the extrema for some
// interpolation tables
void clip_and_get_extrema(fftwf_complex *grid, double lower_limit, double upper_limit,
                          double *grid_min, double *grid_max) {
    double min_buf, max_buf;
    // setting the extrema to the first cell to guarantee it's in the range
    min_buf = *((float *)grid);
    max_buf = *((float *)grid);

    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        float curr;
        index_huge index;
#pragma omp for reduction(max : max_buf) reduction(min : min_buf)
        for (x = 0; x < simulation_options_global->HII_DIM; x++) {
            for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                for (z = 0; z < HII_D_PARA; z++) {
                    index = grid_index_fftw_r(x, y, z, box_dim);
                    // delta cannot be less than -1
                    curr = *((float *)grid + index);
                    *((float *)grid + index) = fmaxf(fmin(curr, upper_limit), lower_limit);

                    if (curr < min_buf) min_buf = curr;
                    if (curr > max_buf) max_buf = curr;
                }
            }
        }
    }
    *grid_min = min_buf;
    *grid_max = max_buf;
}

// TODO: maybe put the grid clipping outside this function
void setup_integration_tables(struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                              struct RadiusSpec rspec, bool need_prev) {
    double min_density, max_density, prev_min_density = 0., prev_max_density = 0.;
    double null_min = 0., null_max = 0;
    ScalingConstants *sc_ptr = &(consts->scale_consts);

    // TODO: instead of putting a random upper limit, put a proper flag for switching of one/both
    // sides of the clipping
    clip_and_get_extrema(fg_struct->deltax_filtered, -1, 1e6, &min_density, &max_density);
    min_density -= 0.001;
    max_density += 0.001;

    if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
        clip_and_get_extrema(fg_struct->log10_mturn_acg_grid_filtered, 0., LOG10_MTURN_MAX,
                             &null_min, &null_max);
    }
    if (astro_options_global->USE_MCGS) {
        // do the same for prev
        clip_and_get_extrema(fg_struct->prev_deltax_filtered, -1, 1e6, &prev_min_density,
                             &prev_max_density);
        clip_and_get_extrema(fg_struct->log10_mturn_mcg_grid_filtered, 0., LOG10_MTURN_MAX,
                             &null_min, &null_max);
    }

    LOG_SUPER_DEBUG("Tb limits d (%.2e,%.2e), m (%.2e,%.2e)", min_density, max_density,
                    consts->M_min, rspec.M_max_R);
    if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
        (astro_options_global->USE_MCGS &&
         astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
        initialise_GL(consts->lnMmin, rspec.ln_M_max_R);
    if (uses_hmf_interpolation(matter_options_global->USE_INTERPOLATION_TABLES)) {
        // Buffers to avoid both zero bin widths and max cell segfault in 2D interptables
        prev_min_density -= 0.001;
        prev_max_density += 0.001;

        // current redshift tables (automatically handles minihalo case)
        initialize_nion_conditional_tables(consts->redshift, min_density, max_density,
                                           consts->M_min, rspec.M_max_R, rspec.M_max_R, sc_ptr,
                                           false);

        // previous redshift tables if needed
        if (need_prev && astro_options_global->USE_MCGS) {
            // NOTE: we intentionally use the lower turnovers at this redshift, but should we be
            // doing the same for the upper turnover?
            initialize_nion_conditional_tables(consts->prev_redshift, prev_min_density,
                                               prev_max_density, consts->M_min, rspec.M_max_R,
                                               rspec.M_max_R, sc_ptr, true);
        }
    }
}

// TODO: We should speed test different configurations, separating grids, parallel sections etc.
//   See the note above copy_filter_transform() for the general idea
//   If we separate by grid we can reuse the clipping function above
void calculate_conditional_nion(IonizedBox *box, IonizedBox *previous_ionize_box,
                                struct FilteredGrids *fg_struct, struct IonBoxConstants *consts,
                                struct RadiusSpec *rspec) {
    double nion_total_acg = 0., nion_total_mcg = 0.;
    // TODO: make proper error tracking through the parallel region
    bool error_flag;
    ScalingConstants *sc_ptr = &(consts->scale_consts);

    int fc_r_idx;
    fc_r_idx = consts->need_mcgs_nion ? rspec->R_index : 0;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        double curr_dens;
        double nion_conditional_acg, nion_conditional_mcg;
        double log10_mturn_acg, log10_mturn_mcg;
        double prev_dens = 0, prev_nion_conditional_acg = 0., prev_nion_conditional_mcg = 0.;
        log10_mturn_acg = log10(
            consts->scale_consts.mturn_acg_homogeneous);  // used if we don't apply inhomogeneous
                                                          // reionization feedback on ACGS
        index_huge index_r, index_f;
#pragma omp for reduction(+ : nion_total_acg, nion_total_mcg)
        for (x = 0; x < box_dim[0]; x++) {
            for (y = 0; y < box_dim[1]; y++) {
                for (z = 0; z < box_dim[2]; z++) {
                    index_f = grid_index_fftw_r(x, y, z, box_dim);
                    index_r = grid_index_general(x, y, z, box_dim);
                    // clip the filtered grids to physical values
                    //  delta cannot be less than -1
                    *((float *)fg_struct->deltax_filtered + index_f) = fmaxf(
                        *((float *)fg_struct->deltax_filtered + index_f), -1. + FRACT_FLOAT_ERR);

                    // <N_rec> cannot be less than zero
                    if (consts->filter_recombinations) {
                        *((float *)fg_struct->N_rec_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->N_rec_filtered + index_f), 0.0);
                    }

                    // x_e has to be between zero and unity
                    if (astro_options_global->USE_TS_FLUCT) {
                        *((float *)fg_struct->xe_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->xe_filtered + index_f), 0.);
                        *((float *)fg_struct->xe_filtered + index_f) =
                            fminf(*((float *)fg_struct->xe_filtered + index_f), 0.999);
                    }

                    // stellar mass & sfr cannot be less than zero
                    if (consts->lagrangian_source_grids) {
                        *((float *)fg_struct->stars_filtered + index_f) =
                            fmaxf(*((float *)fg_struct->stars_filtered + index_f), 0.0);
                        if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                            *((float *)fg_struct->sfr_filtered + index_f) =
                                fmaxf(*((float *)fg_struct->sfr_filtered + index_f), 0.0);
                        }

                        // Ionising photon output
                        nion_conditional_acg = *((float *)fg_struct->stars_filtered + index_f);
                        // Minihalos are taken care of already
                        nion_conditional_mcg = 0.;
                        // The smoothing done with minihalos corrects for sudden changes in M_crit
                        // Nion_smoothed(z,Mcrit) = Nion(z,Mcrit) + (Nion(z_prev,Mcrit_prev) -
                        // Nion(z_prev,Mcrit))
                        prev_nion_conditional_acg = 0.;
                        prev_nion_conditional_mcg = 0.;
                    } else {
                        curr_dens = *((float *)fg_struct->deltax_filtered + index_f);
                        if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                            log10_mturn_acg =
                                *((float *)fg_struct->log10_mturn_acg_grid_filtered + index_f);
                        }
                        if (astro_options_global->USE_MCGS) {
                            log10_mturn_mcg =
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f);

                            nion_conditional_mcg = evaluate_nion_conditional_mcg(
                                curr_dens, log10_mturn_acg, log10_mturn_mcg, consts->growth_factor,
                                consts->M_min, rspec->M_max_R, rspec->M_max_R, rspec->sigma_maxmass,
                                sc_ptr, false);

                            if (previous_ionize_box->nion_unconditional_mcg +
                                    previous_ionize_box->nion_unconditional_acg >
                                1e-4) {
                                prev_dens = *((float *)fg_struct->prev_deltax_filtered + index_f);
                                prev_nion_conditional_acg = evaluate_nion_conditional_acg(
                                    prev_dens, log10_mturn_acg, consts->prev_growth_factor,
                                    consts->M_min, rspec->M_max_R, rspec->M_max_R,
                                    rspec->sigma_maxmass, sc_ptr, true);
                                prev_nion_conditional_mcg = evaluate_nion_conditional_mcg(
                                    prev_dens, log10_mturn_acg, log10_mturn_mcg,
                                    consts->prev_growth_factor, consts->M_min, rspec->M_max_R,
                                    rspec->M_max_R, rspec->sigma_maxmass, sc_ptr, true);
                            } else {
                                prev_nion_conditional_acg = 0.;
                                prev_nion_conditional_mcg = 0.;
                            }
                        }
                        nion_conditional_acg = evaluate_nion_conditional_acg(
                            curr_dens, log10_mturn_acg, consts->growth_factor, consts->M_min,
                            rspec->M_max_R, rspec->M_max_R, rspec->sigma_maxmass, sc_ptr, false);
                    }
                    // save the value of the conditional N_ion
                    // TODO: each of these grids are clipped before filtering, after filtering,
                    //  after the N_ion integration, and after trapezoidal integration here
                    //  we should figure which of these clips are necessary/useful
                    if (consts->need_mcgs_nion) {
                        if (nion_conditional_acg > consts->nion_prefactor_acg)
                            nion_conditional_acg = consts->nion_prefactor_acg;
                        if (nion_conditional_acg < 0.) nion_conditional_acg = 1e-40;
                        if (prev_nion_conditional_acg > consts->nion_prefactor_acg)
                            prev_nion_conditional_acg = consts->nion_prefactor_acg;
                        if (prev_nion_conditional_acg < 0.) prev_nion_conditional_acg = 1e-40;
                        box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                           index_r] =
                            previous_ionize_box
                                ->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                index_r] +
                            nion_conditional_acg - prev_nion_conditional_acg;

                        if (box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] >
                            consts->nion_prefactor_acg)
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] =
                                consts->nion_prefactor_acg;
                        nion_total_acg +=
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        if (isfinite(nion_total_acg) == 0) {
                            LOG_ERROR(
                                "N_ion_acg is either infinite or NaN! %d %g (%d,%d,%d)?: dens %g, "
                                "prev %g",
                                rspec->R_index, rspec->R, x, y, z, curr_dens, prev_dens);
                            LOG_ERROR(
                                "prev box %g intgrl %g curr %g --> %g l10mturn %g (%g)",
                                previous_ionize_box
                                    ->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                    index_r],
                                prev_nion_conditional_acg, nion_conditional_acg,
                                box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                   index_r],
                                log10_mturn_acg,
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f));
                        }

                        if (nion_conditional_mcg > consts->nion_prefactor_mcg)
                            nion_conditional_mcg = consts->nion_prefactor_mcg;
                        if (nion_conditional_mcg < 0.) nion_conditional_mcg = 1e-40;
                        if (prev_nion_conditional_mcg > consts->nion_prefactor_mcg)
                            prev_nion_conditional_mcg = consts->nion_prefactor_mcg;
                        if (prev_nion_conditional_mcg < 0.) prev_nion_conditional_mcg = 1e-40;
                        // TODO: this formatting is awful, try separating the clipping/errors
                        //  into its own loop
                        box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                           index_r] =
                            previous_ionize_box
                                ->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                index_r] +
                            nion_conditional_mcg - prev_nion_conditional_mcg;

                        if (box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] >
                            consts->nion_prefactor_mcg)
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] =
                                consts->nion_prefactor_mcg;
                        nion_total_mcg +=
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        if (isfinite(nion_total_mcg) == 0) {
                            LOG_ERROR(
                                "N_ion_mcg is either infinite or NaN %d R=%g (%d,%d,%d)?: dens "
                                "%g, prev %g",
                                rspec->R_index, rspec->R, x, y, z, curr_dens, prev_dens);
                            LOG_ERROR(
                                "prev box %g intgrl %g curr int %g --> %g  l10mturn %g (%g)",
                                previous_ionize_box
                                    ->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                    index_r],
                                prev_nion_conditional_mcg, nion_conditional_mcg,
                                box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                                   index_r],
                                log10_mturn_mcg,
                                *((float *)fg_struct->log10_mturn_mcg_grid_filtered + index_f));
                            Throw(InfinityorNaNError);
                        }
                    } else {
                        if (!consts->lagrangian_source_grids) {
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r] = nion_conditional_acg;
                        }
                        nion_total_acg += nion_conditional_acg;
                    }
                }
            }
        }
    }  //  end loop through conditional N_ion box
    rspec->nion_conditional_ave_acg = nion_total_acg / HII_TOT_NUM_PIXELS;
    rspec->nion_conditional_ave_mcg = nion_total_mcg / HII_TOT_NUM_PIXELS;
}

static int setup_radii(struct RadiusSpec *volatile *rspec_array, struct IonBoxConstants *consts) {
    double maximum_radius = fmin(astro_params_global->R_BUBBLE_MAX,
                                 physconst.l_factor * simulation_options_global->BOX_LEN);

    double cell_length_factor = physconst.l_factor;
    // TODO: figure out why this is used in such a specific case
    if (consts->lagrangian_source_grids && !astro_options_global->IONISE_ENTIRE_SPHERE &&
        (consts->pixel_length < 1))
        cell_length_factor = 1.;

    double minimum_radius =
        fmax(astro_params_global->R_BUBBLE_MIN, cell_length_factor * consts->pixel_length);
    /* The continuous closure always includes the unsmoothed cell, including
     * when no positive grid radius fits below the configured maximum. */
    if (astro_options_global->PHOTON_CONS_TYPE == PHOTON_CONS_CONTINUOUS_BUDGET)
        maximum_radius = fmax(maximum_radius, minimum_radius);

    // minimum number such that min_R*delta^N > max_R
    if (!(astro_params_global->DELTA_R_HII_FACTOR > 1.)) Throw(ValueError);
    double count = log(maximum_radius / minimum_radius) / log(astro_params_global->DELTA_R_HII_FACTOR) + 1.;
    if (!(count >= 1. && count <= INT_MAX)) Throw(ValueError);
    int n_radii = (int)count;
    *rspec_array = calloc((size_t)n_radii, sizeof(**rspec_array));
    if (!*rspec_array) Throw(MemoryAllocError);

    // We want the following behaviour from our radius Values:
    //   The smallest radius is the cell size or global min
    //   The largest radius is the box size of global max
    //   Each step is set by multiplying by the same factor
    // This is not possible for most sets of these three parameters
    //   so we let the first step (largest -> second largest) be different,
    //   finding the other radii by stepping *up* from the minimum
    int i;
    for (i = 0; i < n_radii; i++) {
        (*rspec_array)[i].R_index = i;
        (*rspec_array)[i].R = minimum_radius * pow(astro_params_global->DELTA_R_HII_FACTOR, i);
        // TODO: is this necessary? prevents the last step being small, but could hide some
        //  unexpected behaviour/bugs if it finishes earlier than n_radii-2
        if ((*rspec_array)[i].R > maximum_radius - FRACT_FLOAT_ERR) {
            (*rspec_array)[i].R = maximum_radius;
            n_radii = i + 1;  // also ends the loop after this iteration
        }
        (*rspec_array)[i].M_max_R = RtoM((*rspec_array)[i].R);
        (*rspec_array)[i].ln_M_max_R = log((*rspec_array)[i].M_max_R);
        (*rspec_array)[i].sigma_maxmass = sigma_z0((*rspec_array)[i].M_max_R);
    }
    LOG_DEBUG("set max radius: %f", (*rspec_array)[n_radii - 1].R);
    return n_radii;
}

void find_ionised_regions(IonizedBox *box, IonizedBox *previous_ionize_box,
                          PerturbedField *perturbed_field, TsBox *spin_temp,
                          struct RadiusSpec rspec, struct IonBoxConstants *consts,
                          struct FilteredGrids *fg_struct, double nion_limit_acg,
                          double nion_limit_mcg, struct PhotonBudgetCache *pc) {
    double mean_fix_term_acg = 1.;
    double mean_fix_term_mcg = 1.;
    int fc_r_idx;
    fc_r_idx = consts->need_mcgs_nion ? rspec.R_index : 0;

    LOG_SUPER_DEBUG(
        "Unconditional N_ion ACG (MCG) %.3e (%.3e) box mean N_ion %.3e (%.3e) ratio %.3e (%.3e)",
        box->nion_unconditional_acg, box->nion_unconditional_mcg, rspec.nion_conditional_ave_acg,
        rspec.nion_conditional_ave_mcg,
        box->nion_unconditional_acg / rspec.nion_conditional_ave_acg,
        box->nion_unconditional_mcg / rspec.nion_conditional_ave_mcg);
    if (consts->fix_mean) {
        mean_fix_term_acg = box->nion_unconditional_acg / rspec.nion_conditional_ave_acg;
        if (astro_options_global->USE_MCGS) {
            mean_fix_term_mcg = box->nion_unconditional_mcg / rspec.nion_conditional_ave_mcg;
        }
    }
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
    {
        int x, y, z;
        double curr_dens, curr_nion_acg, curr_nion_mcg;
        double rec, xHII_from_xrays, res_xH;
        index_huge index_r, index_f, index_rec;
#pragma omp for
        for (x = 0; x < box_dim[0]; x++) {
            for (y = 0; y < box_dim[1]; y++) {
                for (z = 0; z < box_dim[2]; z++) {
                    index_r = grid_index_general(x, y, z, box_dim);
                    index_f = grid_index_fftw_r(x, y, z, box_dim);
                    // Use unfiltered density for CELL_RECOMB case, since "nion" represents
                    // photons
                    //   reaching the central cell rather than photons in the entire sphere
                    // If we don't filter on the last step, might as well use the original field to
                    // prevent aliasing?
                    if (rspec.R_index == 0)
                        curr_dens = perturbed_field->density[index_r] *
                                    consts->photoncons_adjustment_factor;
                    else
                        curr_dens = *((float *)fg_struct->deltax_filtered + index_f);

                    if (consts->lagrangian_source_grids) {
                        curr_nion_acg = *((float *)fg_struct->stars_filtered + index_f);
                    } else {
                        curr_nion_acg =
                            box->nion_conditional_filtered_acg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                    }
                    curr_nion_acg = mean_fix_term_acg * curr_nion_acg;

                    // Since the emissivity fields give ionising photon output, this term accounts
                    // for the local density of absorbers
                    //   We have separated the source/absorber filtering in the halo model so this
                    //   is necessary
                    if (consts->lagrangian_source_grids) curr_nion_acg *= 1 / (1 + curr_dens);

                    // MCGs are already included in the halo model
                    curr_nion_mcg = 0.;
                    if (consts->need_mcgs_nion) {
                        curr_nion_mcg =
                            box->nion_conditional_filtered_mcg[fc_r_idx * HII_TOT_NUM_PIXELS +
                                                               index_r];
                        curr_nion_mcg = mean_fix_term_mcg * curr_nion_mcg;
                    }

                    if (consts->mass_dep_zeta) {
                        if (curr_nion_acg < nion_limit_acg) curr_nion_acg = nion_limit_acg;
                        if (astro_options_global->USE_MCGS) {
                            if (curr_nion_mcg < nion_limit_mcg) curr_nion_mcg = nion_limit_mcg;
                        }
                    }

                    if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                        // number of recombinations per mean baryon
                        if (astro_options_global->CELL_RECOMB) {
                            index_rec =
                                (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS)
                                    ? index_r
                                    : 0;
                            rec = previous_ionize_box->cumulative_recombinations[index_rec];
                        } else
                            rec = (*((float *)fg_struct->N_rec_filtered + index_f));

                        // number of recombinations per baryon inside cell/filter
                        rec /= (1. + curr_dens);
                    } else {
                        rec = 0.;
                    }

                    // adjust the denominator of the collapse fraction for the residual electron
                    // fraction in the neutral medium
                    if (astro_options_global->USE_TS_FLUCT) {
                        xHII_from_xrays = *((float *)fg_struct->xe_filtered + index_f);
                    } else {
                        xHII_from_xrays = 0.;
                    }

#if LOG_LEVEL >= SUPER_DEBUG_LEVEL
                    if (x + y + z == 0) {
                        LOG_SUPER_DEBUG(
                            "Cell 0: R=%.1f | d %.4e | N_ion %.4e (%.4e) | rec %.4e | X %.4e",
                            rspec.R, curr_dens, curr_nion_acg, curr_nion_mcg, rec, xHII_from_xrays);
                    }
#endif

                    if (pc) {
                        pc_record_scale(pc, (size_t)index_r, rspec.R_index,
                                        curr_nion_acg + curr_nion_mcg, rec,
                                        xHII_from_xrays, consts->gamma_prefactor);
                        continue;
                    }

                    // check if fully ionized!
                    if ((curr_nion_acg + curr_nion_mcg >
                         (1. - xHII_from_xrays) * (1.0 + rec))) {  // IONIZED!!
                        /* Passive largest-crossing diagnostic. Radii are visited
                         * from largest to smallest; a crossed centre is set to
                         * zero below, so later radii cannot overwrite this value.
                         * The legacy mean_free_path and Gamma paths are unchanged. */
                        if (matter_options_global->STORE_ES_RADIUS &&
                            box->neutral_fraction[index_r] > FRACT_FLOAT_ERR) {
                            box->es_crossing_radius[index_r] = rspec.R;
                        }
                        // if this is the first crossing of the ionization barrier for this cell
                        // (largest R), record the gamma this assumes photon-starved growth of HII
                        // regions...  breaks down post EoR
                        if (uses_recombination(astro_options_global->RECOMB_MODEL) &&
                            (box->neutral_fraction[index_r] > FRACT_FLOAT_ERR)) {
                            if (consts->lagrangian_source_grids) {
                                box->ionisation_rate_G12[index_r] =
                                    rspec.R * consts->gamma_prefactor / (1 + curr_dens) *
                                    (*((float *)fg_struct->sfr_filtered + index_f));
                            } else {
                                box->ionisation_rate_G12[index_r] = rspec.R *
                                                                    consts->gamma_prefactor *
                                                                    (curr_nion_acg + curr_nion_mcg);
                            }
                            if (!matter_options_global->MINIMIZE_MEMORY) {
                                box->mean_free_path[index_r] = rspec.R;
                            }
                        }

                        // keep track of the first time this cell is ionized (earliest time)
                        if (previous_ionize_box->z_reion[index_r] < 0) {
                            box->z_reion[index_r] = consts->redshift;  // TODO: stored_redshift???
                        } else {
                            box->z_reion[index_r] = previous_ionize_box->z_reion[index_r];
                        }

                        // FLAG CELL(S) AS IONIZED
                        if (!astro_options_global->IONISE_ENTIRE_SPHERE)  // center method
                            box->neutral_fraction[index_r] = 0;
                        else  // sphere method
                            update_in_sphere(box->neutral_fraction,
                                             simulation_options_global->HII_DIM, HII_D_PARA,
                                             rspec.R / (simulation_options_global->BOX_LEN),
                                             x / (simulation_options_global->HII_DIM + 0.0),
                                             y / (simulation_options_global->HII_DIM + 0.0),
                                             z / (HII_D_PARA + 0.0));
                    }  // end ionized
                       // If not fully ionized, then assign partial ionizations
                    else if (rspec.R_index == 0 && (box->neutral_fraction[index_r] > TINY)) {
                        // NOTE: Previously there was an RNG model here which multiplied N_ion by a
                        // sampled
                        //   Poisson/<Poisson> term if 1/5 < M_coll / M_min < 5. This only ever
                        //   affected the old parametrisation due to the M_min term.

                        res_xH = 1. - curr_nion_acg - curr_nion_mcg;
                        // put the partial ionization here because we need to exclude
                        // xHII_from_xrays...
                        if (!matter_options_global->MINIMIZE_MEMORY) {
                            if (astro_options_global->USE_TS_FLUCT) {
                                box->kinetic_temperature[index_r] =
                                    ComputePartiallyIonizedTemperature(
                                        spin_temp->kinetic_temp_neutral[index_r], res_xH,
                                        consts->T_re);
                            } else {
                                box->kinetic_temperature[index_r] =
                                    ComputePartiallyIonizedTemperature(
                                        consts->TK_nofluct *
                                            (1 + consts->adia_TK_term *
                                                     perturbed_field->density[index_r]),
                                        res_xH, consts->T_re);
                            }
                        }
                        res_xH -= xHII_from_xrays;

                        // and make sure fraction doesn't blow up for underdense pixels
                        if (res_xH < 0)
                            res_xH = 0;
                        else if (res_xH > 1)
                            res_xH = 1;

                        box->neutral_fraction[index_r] = res_xH;

                    }  // end partial ionizations at last filtering step
                }  // k
            }  // j
        }  // i
    }
}

void set_ionized_temperatures(IonizedBox *box, PerturbedField *perturbed_field, TsBox *spin_temp,
                              struct IonBoxConstants *consts) {
    int x, y, z;
    int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                      HII_D_PARA};

    index_huge idx;
#pragma omp parallel private(x, y, z, idx) num_threads(simulation_options_global -> N_THREADS)
    {
        float thistk;
#pragma omp for
        for (x = 0; x < simulation_options_global->HII_DIM; x++) {
            for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                for (z = 0; z < HII_D_PARA; z++) {
                    idx = grid_index_general(x, y, z, box_dim);
                    if ((box->z_reion[idx] > 0) && (box->neutral_fraction[idx] < TINY)) {
                        box->kinetic_temperature[idx] = ComputeFullyIonizedTemperature(
                            box->z_reion[idx], consts->stored_redshift,
                            perturbed_field->density[idx], consts->T_re);
                        // Below sometimes (very rare though) can happen when the density drops too
                        // fast and to below T_HI
                        if (astro_options_global->USE_TS_FLUCT) {
                            if (box->kinetic_temperature[idx] <
                                spin_temp->kinetic_temp_neutral[idx])
                                box->kinetic_temperature[idx] =
                                    spin_temp->kinetic_temp_neutral[idx];
                        } else {
                            thistk = consts->TK_nofluct *
                                     (1 + consts->adia_TK_term * perturbed_field->density[idx]);
                            if (box->kinetic_temperature[idx] < thistk)
                                box->kinetic_temperature[idx] = thistk;
                        }
                    }
                }
            }
        }
    }

    for (x = 0; x < simulation_options_global->HII_DIM; x++) {
        for (y = 0; y < simulation_options_global->HII_DIM; y++) {
            for (z = 0; z < HII_D_PARA; z++) {
                idx = grid_index_general(x, y, z, box_dim);
                if (isfinite(box->kinetic_temperature[idx]) == 0) {
                    LOG_ERROR(
                        "Tk after fully ionization is either infinite or a Nan. Something has gone "
                        "wrong in the temperature calculation: z_re=%.4f, redshift=%.4f, "
                        "curr_dens=%.4e",
                        box->z_reion[idx], consts->stored_redshift, perturbed_field->density[idx]);
                    Throw(InfinityorNaNError);
                }
            }
        }
    }
}

void set_recombination_rates(IonizedBox *box, IonizedBox *previous_ionize_box,
                             PerturbedField *perturbed_field, struct IonBoxConstants *consts,
                             float global_xHI, float global_photionization_rate) {
    if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS) {
        // Homogeneous recombination rate
        double dNrec_global =
            splined_recombination_rate(consts->stored_redshift, global_photionization_rate) *
            consts->fabs_dtdz * consts->dz * (1. - global_xHI);
        double cumulative_recomb_global =
            previous_ionize_box->cumulative_recombinations[0] + dNrec_global;
        if (isfinite(cumulative_recomb_global) == 0) {
            LOG_ERROR(
                "RECOMB: non-finite cumulative recombinations: d %.4e | G12 %.4e | xH %.4e ==> "
                "dNrec %.4e Nrec_last (%.4e --> %.4e)",
                1., global_photionization_rate, global_xHI, dNrec_global,
                previous_ionize_box->cumulative_recombinations[0], cumulative_recomb_global);
            Throw(InfinityorNaNError);
        }
        box->cumulative_recombinations[0] = cumulative_recomb_global;
    } else if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_INHOMOGENEOUS) {
        // Inhomogeneous recombination rate
        bool finite_error = false;
        int box_dim[3] = {simulation_options_global->HII_DIM, simulation_options_global->HII_DIM,
                          HII_D_PARA};
#pragma omp parallel num_threads(simulation_options_global->N_THREADS)
        {
            int x, y, z;
            double curr_dens, dNrec;
            double z_eff;
            index_huge idx;
#pragma omp for
            for (x = 0; x < simulation_options_global->HII_DIM; x++) {
                for (y = 0; y < simulation_options_global->HII_DIM; y++) {
                    for (z = 0; z < HII_D_PARA; z++) {
                        // use the original density and redshift for the snapshot (not the adjusted
                        // redshift) Only want to use the adjusted redshift for the ionisation field
                        // NOTE: but the structure field wasn't adjusted, this seems wrong
                        // curr_dens = 1.0 + (perturbed_field->density[idx]) /
                        // adjustment_factor;
                        idx = grid_index_general(x, y, z, box_dim);
                        curr_dens = 1.0 + (perturbed_field->density[idx]);
                        z_eff = pow(curr_dens, 1.0 / 3.0);
                        z_eff *= (1 + consts->stored_redshift);

                        dNrec =
                            splined_recombination_rate(z_eff - 1., box->ionisation_rate_G12[idx]) *
                            consts->fabs_dtdz * consts->dz * (1. - box->neutral_fraction[idx]);

                        if (isfinite(dNrec) == 0) {
                            finite_error = true;
                            LOG_ERROR(
                                "RECOMB: non-finite cell (%d,%d,%d): d %.4e | G12 %.4e | xH %.4e "
                                "==> "
                                "dNrec %.4e Nrec_last (%.4e --> %.4e)",
                                x, y, z, curr_dens, box->ionisation_rate_G12[idx],
                                box->neutral_fraction[idx], dNrec,
                                previous_ionize_box->cumulative_recombinations[idx],
                                box->cumulative_recombinations[idx]);
                        }

                        box->cumulative_recombinations[idx] =
                            previous_ionize_box->cumulative_recombinations[idx] + dNrec;

#if LOG_LEVEL >= SUPER_DEBUG_LEVEL
                        if (x + y + z == 0) {
                            LOG_SUPER_DEBUG(
                                "Cell 0: d %.4e | G12 %.4e | xH %.4e ==> dNrec %.4e Nrec (%.4e --> "
                                "%.4e)",
                                curr_dens, box->ionisation_rate_G12[idx],
                                box->neutral_fraction[idx], dNrec,
                                previous_ionize_box->cumulative_recombinations[idx],
                                box->cumulative_recombinations[idx]);
                        }
#endif
                    }
                }
            }
        }

        if (finite_error) {
            LOG_ERROR("Recombinations have returned either an infinite or NaN value.");
            Throw(InfinityorNaNError);
        }
    }
}

int ComputeIonizedBox(float redshift, float prev_redshift, PerturbedField *perturbed_field,
                      PerturbedField *previous_perturbed_field, IonizedBox *previous_ionize_box,
                      TsBox *spin_temp, EmissivityFields *emissivity_fields,
                      InitialConditions *ini_boxes, IonizedBox *box) {
    int status = 0;
    /* These allocations outlive the setjmp frame on a native error. */
    struct PhotonBudgetCache *volatile pc_cache = NULL;
    struct RadiusSpec *volatile radii_spec = NULL;

    /* C callers may reuse output structs across modes; disabled PC diagnostics
     * must not retain an earlier calibration's values. */
    box->pc_photons = box->pc_ionized_atoms = box->pc_ionized_atoms_total = 0.;
    box->pc_xray_ionized_atoms = box->pc_xray_baseline_roundoff = 0.;
    box->pc_recombinations = box->pc_recombination_previous = 0.;
    box->pc_remaining_photons = box->pc_budget_residual = 0.;
    box->pc_amplitude_low = box->pc_amplitude_high = box->pc_boundary_weight = 0.;
    box->pc_count_tolerance = 0.;
    box->pc_evaluations = box->pc_status = 0;

    Try {  // This Try brackets the whole function, so we don't indent.
        if (matter_options_global->STORE_ES_RADIUS) {
            if (astro_options_global->PHOTON_CONS_TYPE != PHOTON_CONS_NONE ||
                astro_options_global->IONISE_ENTIRE_SPHERE ||
                simulation_options_global->HII_DIM <= 1 || HII_D_PARA <= 1 ||
                box->es_crossing_radius == NULL) {
                LOG_ERROR("STORE_ES_RADIUS requires native centre-cell ES on a 3D grid and an allocated diagnostic output");
                Throw(ValueError);
            }
            /* C callers may reuse output storage; no-crossing cells must not
             * retain a radius from a previous calculation. */
            for (index_huge j = 0; j < HII_TOT_NUM_PIXELS; ++j)
                box->es_crossing_radius[j] = 0.f;
        }
        bool continuous_budget =
            astro_options_global->PHOTON_CONS_TYPE == PHOTON_CONS_CONTINUOUS_BUDGET;
        bool use_global_budget = continuous_budget ||
            astro_options_global->PHOTON_CONS_TYPE == PHOTON_CONS_GLOBAL_BUDGET;
        bool use_source_grid_budget =
            use_global_budget && matter_options_global->SOURCE_MODEL == SOURCE_MODEL_L_INTEGRAL;
        double source_grid_photons = 0.;
        if (use_global_budget) {
            if ((!use_source_grid_budget && matter_options_global->SOURCE_MODEL != SOURCE_MODEL_E_INTEGRAL) ||
                astro_options_global->IONISE_ENTIRE_SPHERE || astro_options_global->USE_EXP_FILTER ||
                simulation_options_global->HII_DIM <= 1 || HII_D_PARA <= 1) {
                LOG_ERROR("global-budget requires E-INTEGRAL or L-INTEGRAL, centre-cell ES, no exponential filter, and a three-dimensional grid");
                Throw(ValueError);
            }
            if (continuous_budget && !use_source_grid_budget) {
                LOG_ERROR("continuous-budget requires L-INTEGRAL coeval sources");
                Throw(ValueError);
            }
            if (use_source_grid_budget) {
                if (astro_options_global->USE_MCGS || astro_options_global->USE_TS_FLUCT ||
                    astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK ||
                    uses_recombination(astro_options_global->RECOMB_MODEL)) {
                    LOG_ERROR("L-INTEGRAL global-budget supports coeval ACG sources without Ts fluctuations, recombinations or reionization feedback");
                    Throw(ValueError);
                }
                source_grid_photons = pc_count_lagrangian_photons(emissivity_fields);
            }
        }
        LOG_DEBUG("input values:");
        LOG_DEBUG("redshift=%f, prev_redshift=%f", redshift, prev_redshift);
#if LOG_LEVEL >= DEBUG_LEVEL
        writeSimulationOptions(simulation_options_global);
        writeMatterOptions(matter_options_global);
        writeCosmoParams(cosmo_params_global);
        writeAstroParams(astro_params_global);
        writeAstroOptions(astro_options_global);
#endif

        // Makes the parameter structs visible to a variety of functions/macros
        // Do each time to avoid Python garbage collection issues
        omp_set_num_threads(simulation_options_global->N_THREADS);

        index_huge ct;

        double global_xH;

        struct IonBoxConstants ionbox_constants;
        set_ionbox_constants(redshift, prev_redshift, &ionbox_constants);

#pragma omp parallel shared(box) private(ct) num_threads(simulation_options_global -> N_THREADS)
        {
#pragma omp for
            for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                box->z_reion[ct] = -1.0;
            }
        }

        LOG_SUPER_DEBUG("z_reion init: ");
        debugSummarizeBox(box->z_reion, simulation_options_global->HII_DIM,
                          simulation_options_global->HII_DIM, HII_D_PARA, STANDARD_LAYOUT, "  ");

        // Modify the current sampled redshift to a redshift which matches the expected filling
        // factor given our astrophysical parameterisation. This is the photon non-conservation
        // correction
        float absolute_delta_z = 0.;
        float redshift_pc, stored_redshift_pc;
        if (astro_options_global->PHOTON_CONS_TYPE == PHOTON_CONS_Z) {
            redshift_pc = redshift;
            adjust_redshifts_for_photoncons(simulation_options_global->ZPRIME_STEP_FACTOR,
                                            &redshift_pc, &stored_redshift_pc, &absolute_delta_z);
            ionbox_constants.redshift = redshift_pc;
            ionbox_constants.stored_redshift = stored_redshift_pc;
            ionbox_constants.photoncons_adjustment_factor =
                dicke(redshift_pc) / dicke(stored_redshift_pc);
            // TODO: if we want this to work with minihalos we need to change prev_redshift too
            LOG_DEBUG("PhotonCons data:");
            LOG_DEBUG("original redshift=%f, updated redshift=%f delta-z = %f", stored_redshift_pc,
                      redshift_pc, absolute_delta_z);
            if (isfinite(redshift_pc) == 0 || isfinite(absolute_delta_z) == 0) {
                LOG_ERROR("Updated photon non-conservation redshift is either infinite or NaN!");
                LOG_ERROR(
                    "This can sometimes occur when reionisation stalls (i.e. extremely low"
                    "F_ESC or F_STAR or not enough sources)");
                Throw(PhotonConsError);
            }
        }
        /////////////////////////////////   BEGIN INITIALIZATION //////////////////////////////////

        int n_radii;
        n_radii = setup_radii(&radii_spec, &ionbox_constants);
        if (use_global_budget)
            pc_cache = pc_allocate_cache(n_radii, radii_spec, spin_temp,
                                         continuous_budget ? emissivity_fields->n_ion : NULL);

        // CONSTRUCT GRIDS OUTSIDE R LOOP HERE
        // if we don't have a previous ionised box, make a fake one here
        if (prev_redshift < 1)
            setup_first_z_prevbox(previous_ionize_box, previous_perturbed_field, n_radii);

        struct FilteredGrids *grid_struct = NULL;
        if (!continuous_budget) allocate_fftw_grids(&grid_struct);

        // Find the mass limits and average turnovers
        double mturn_acg_avg = 0., mturn_mcg_avg = 0.;
        if (ionbox_constants.lagrangian_source_grids) {
            // Here these are only used for the global calculations
            box->log10_mturn_ave_acg = emissivity_fields->log10_mturn_acg_ave;
            box->log10_mturn_ave_mcg = emissivity_fields->log10_mturn_mcg_ave;
            mturn_acg_avg = pow(10., emissivity_fields->log10_mturn_acg_ave);
            mturn_mcg_avg = pow(10., emissivity_fields->log10_mturn_mcg_ave);
        } else if (ionbox_constants.mass_dep_zeta) {
            LOG_SUPER_DEBUG(
                "Calculating and outputting Mcrit boxes for atomic and molecular halos...");
            calculate_mcrit_boxes(previous_ionize_box, spin_temp, ini_boxes, &ionbox_constants,
                                  grid_struct->log10_mturn_acg_grid_unfiltered,
                                  grid_struct->log10_mturn_mcg_grid_unfiltered,
                                  &(box->log10_mturn_ave_acg), &(box->log10_mturn_ave_mcg));

            mturn_acg_avg = pow(10., box->log10_mturn_ave_acg);
            mturn_mcg_avg = pow(10., box->log10_mturn_ave_mcg);
            LOG_DEBUG("average log10 turnover masses are %.2f and %.2f for ACGs and MCGs",
                      box->log10_mturn_ave_acg, box->log10_mturn_ave_mcg);
        } else {
            // just store the sharp cutoff mass
            mturn_acg_avg = ionbox_constants.M_min;
            box->log10_mturn_ave_acg = log10(ionbox_constants.M_min);
            box->log10_mturn_ave_mcg = 0.0;  // not used
        }
        // lets check if we are going to bother with computing the inhmogeneous field at all...
        global_xH = 0.0;

        if (astro_options_global->INTEGRATION_METHOD_ACGS == INTEGRATION_METHOD_GAUSS_LEGENDRE ||
            (astro_options_global->USE_MCGS &&
             astro_options_global->INTEGRATION_METHOD_MCGS == INTEGRATION_METHOD_GAUSS_LEGENDRE))
            initialise_GL(ionbox_constants.lnMmin, ionbox_constants.lnMmax_gl);

        double nion_limit_acg;
        double nion_limit_mcg;
        set_unconditional_nion(&ionbox_constants, previous_ionize_box, box, mturn_acg_avg,
                               mturn_mcg_avg, &nion_limit_acg, &nion_limit_mcg);
        double unconditional_nion = box->nion_unconditional_acg + box->nion_unconditional_mcg;

        // TODO: change this from an if-else to an early-exit / cleanup call
        if (continuous_budget) {
            pc_filter_supply(pc_cache, perturbed_field, radii_spec, &ionbox_constants);
            pc_project_budget(pc_cache, box, previous_ionize_box, perturbed_field, spin_temp,
                              &ionbox_constants, source_grid_photons);
            if (!matter_options_global->MINIMIZE_MEMORY)
                set_ionized_temperatures(box, perturbed_field, spin_temp, &ionbox_constants);
            box->nion_unconditional_acg = source_grid_photons / HII_TOT_NUM_PIXELS;
            box->nion_unconditional_mcg = 0.;
            for (size_t j = 0; j < pc_cache->ncell; ++j) global_xH += box->neutral_fraction[j];
            global_xH /= pc_cache->ncell;
        } else if (unconditional_nion < HII_ROUND_ERR && !use_global_budget) {  // way too small to ionize anything...
            LOG_DEBUG("Unconditional N_ion %.3e too small to ionize, stopping early",
                      unconditional_nion);
            global_xH = set_fully_neutral_box(box, spin_temp, perturbed_field, &ionbox_constants);
        } else {
            // DO THE R2C TRANSFORMS
            // TODO: add debug average printing to these boxes
            // TODO: put a flag for to turn off clipping instead of putting the wide limits
            prepare_box_for_filtering(perturbed_field->density, grid_struct->deltax_unfiltered,
                                      ionbox_constants.photoncons_adjustment_factor, -1., 1e6);
            if (ionbox_constants.lagrangian_source_grids) {
                prepare_box_for_filtering(emissivity_fields->n_ion, grid_struct->stars_unfiltered,
                                          1., 0., 1e20);
                if (uses_recombination(astro_options_global->RECOMB_MODEL)) {
                    prepare_box_for_filtering(emissivity_fields->fesc_weighted_sfrd,
                                              grid_struct->sfr_unfiltered, 1., 0., 1e20);
                }
            } else {
                if (astro_options_global->USE_REIONIZATION_PHOTOHEATING_FEEDBACK) {
                    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM,
                                 simulation_options_global->HII_DIM, HII_D_PARA,
                                 simulation_options_global->N_THREADS,
                                 grid_struct->log10_mturn_acg_grid_unfiltered);
                    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
                        grid_struct->log10_mturn_acg_grid_unfiltered[ct] /=
                            (float)HII_TOT_NUM_PIXELS;
                    }
                }
                if (astro_options_global->USE_MCGS) {
                    prepare_box_for_filtering(previous_perturbed_field->density,
                                              grid_struct->prev_deltax_unfiltered, 1., -1, 1e6);
                    // since the turnover mass boxes were assigned separately (they needed more
                    // complex functions)...
                    dft_r2c_cube(matter_options_global->USE_FFTW_WISDOM,
                                 simulation_options_global->HII_DIM, HII_D_PARA,
                                 simulation_options_global->N_THREADS,
                                 grid_struct->log10_mturn_mcg_grid_unfiltered);
                    for (ct = 0; ct < HII_KSPACE_NUM_PIXELS; ct++) {
                        grid_struct->log10_mturn_mcg_grid_unfiltered[ct] /=
                            (float)HII_TOT_NUM_PIXELS;
                    }
                }
            }
            if (astro_options_global->USE_TS_FLUCT) {
                prepare_box_for_filtering(spin_temp->xray_ionised_fraction,
                                          grid_struct->xe_unfiltered, 1., 0, 1.);
            }

            if (ionbox_constants.filter_recombinations) {
                prepare_box_for_filtering(previous_ionize_box->cumulative_recombinations,
                                          grid_struct->N_rec_unfiltered, 1., 0, 1e20);
            }
            LOG_SUPER_DEBUG("FFTs performed");

            // *************************************************************************************
            // //
            // ***************** LOOP THROUGH THE FILTER RADII (in Mpc)  ***************************
            // //
            // *************************************************************************************
            // // set the max radius we will use, making sure we are always sampling the same values
            // of radius (this avoids aliasing differences w redshift)

            int R_ct;
            struct RadiusSpec curr_radius;
            for (R_ct = n_radii; R_ct--;) {
                curr_radius = radii_spec[R_ct];

                // TODO: As far as I can tell, This was the previous behaviour with the while loop
                //   So if the cell size is smaller than the minimum mass (rare) we still filter the
                //   last step and don't assign any partial ionisaitons
                if (ionbox_constants.M_min > RtoM(curr_radius.R)) {
                    LOG_DEBUG("Radius %.2e Mass %.2e smaller than minimum %.2e, stopping...",
                              radii_spec[R_ct].R, radii_spec[R_ct].M_max_R, ionbox_constants.M_min);
                    break;
                }
                LOG_ULTRA_DEBUG("while loop for until RtoM(R)=%f reaches M_MIN=%f",
                                RtoM(curr_radius.R), ionbox_constants.M_min);

                // do all the filtering and inverse transform
                copy_filter_transform(grid_struct, &ionbox_constants, curr_radius);

                bool need_prev_ion = astro_options_global->USE_MCGS &&
                                     (previous_ionize_box->nion_unconditional_mcg +
                                          previous_ionize_box->nion_unconditional_acg >
                                      1e-4);

                if (!ionbox_constants.lagrangian_source_grids) {
                    setup_integration_tables(grid_struct, &ionbox_constants, curr_radius,
                                             need_prev_ion);
                }

                calculate_conditional_nion(box, previous_ionize_box, grid_struct, &ionbox_constants,
                                           &curr_radius);
                // To avoid ST_over_PS becoming nan when N_ion = 0, I set N_ion = FRACT_FLOAT_ERR.
                // TODO: This was the previous behaviour, but is this right?
                // setting the *total* to the minimum for the adjustment factor,
                // then clipping the grid in the loop below?
                if (ionbox_constants.mass_dep_zeta) {
                    if (curr_radius.nion_conditional_ave_acg <= nion_limit_acg)
                        curr_radius.nion_conditional_ave_acg = nion_limit_acg;
                    if (astro_options_global->USE_MCGS) {
                        if (curr_radius.nion_conditional_ave_mcg <= nion_limit_mcg)
                            curr_radius.nion_conditional_ave_mcg = nion_limit_mcg;
                    }
                } else {
                    if (curr_radius.nion_conditional_ave_acg <= FRACT_FLOAT_ERR)
                        curr_radius.nion_conditional_ave_acg = FRACT_FLOAT_ERR;
                }

                find_ionised_regions(box, previous_ionize_box, perturbed_field, spin_temp,
                                     curr_radius, &ionbox_constants, grid_struct, nion_limit_acg,
                                     nion_limit_mcg, pc_cache);
                if (pc_cache && curr_radius.R_index == 0) pc_cache->have_local = true;

#if LOG_LEVEL >= ULTRA_DEBUG_LEVEL
                LOG_ULTRA_DEBUG("z_reion after R=%f: ", curr_radius.R);
                debugSummarizeBox(box->z_reion, simulation_options_global->HII_DIM,
                                  simulation_options_global->HII_DIM, HII_D_PARA, STANDARD_LAYOUT,
                                  "  ");
#endif
            }
            if (pc_cache) {
                double photons = use_source_grid_budget ? source_grid_photons :
                    pc_cache->ncell * (box->nion_unconditional_acg + box->nion_unconditional_mcg);
                pc_calibrate(pc_cache, box, previous_ionize_box, perturbed_field, spin_temp,
                             &ionbox_constants, photons);
            }
            if (!matter_options_global->MINIMIZE_MEMORY) {
                set_ionized_temperatures(box, perturbed_field, spin_temp, &ionbox_constants);
            }

            // find the neutral fraction
            global_xH = 0;
            float global_photoionization_rate = 0;

#pragma omp parallel shared(box) private(ct) num_threads(simulation_options_global -> N_THREADS)
            {
#pragma omp for reduction(+ : global_xH, global_photoionization_rate)
                for (ct = 0; ct < HII_TOT_NUM_PIXELS; ct++) {
                    global_xH += box->neutral_fraction[ct];
                    if (astro_options_global->RECOMB_MODEL == RECOMB_MODEL_HOMOGENEOUS) {
                        global_photoionization_rate += box->ionisation_rate_G12[ct];
                    }
                }
            }
            global_xH /= (float)HII_TOT_NUM_PIXELS;
            global_photoionization_rate /= (float)HII_TOT_NUM_PIXELS;

            if (isfinite(global_xH) == 0) {
                LOG_ERROR(
                    "Neutral fraction is either infinite or a Nan. Something has gone wrong in the "
                    "ionisation calculation!");
                Throw(InfinityorNaNError);
            }

            // update the N_rec field
            if (uses_recombination(astro_options_global->RECOMB_MODEL) && !pc_cache) {
                set_recombination_rates(box, previous_ionize_box, perturbed_field,
                                        &ionbox_constants, global_xH, global_photoionization_rate);
            }

            if (use_source_grid_budget) {
                box->nion_unconditional_acg = source_grid_photons / HII_TOT_NUM_PIXELS;
                box->nion_unconditional_mcg = 0.;
            } else if (!ionbox_constants.fix_mean) {
                // if we don't fix the mean, make the nion_unconditional in the output reflect the
                // box since currently it is the global expected mean from the Unconditional MF
                box->nion_unconditional_acg = curr_radius.nion_conditional_ave_acg;
                box->nion_unconditional_mcg = curr_radius.nion_conditional_ave_mcg;
            }
        }

        LOG_DEBUG("global_xH = %e", global_xH);
        if (grid_struct) free_fftw_grids(grid_struct);

        // This function checks for allocation so don't worry about double-freeing tables
        free_conditional_tables();

        LOG_DEBUG("finished!\n");

    }  // End of Try()

    Catch(status) {}
    free(radii_spec);
    pc_free_cache(pc_cache);
    return status;
}
