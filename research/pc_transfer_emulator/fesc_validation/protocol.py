"""Frozen design for the ACG escape-fraction validation campaign."""

from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts

TRAIN_SEED = 34791
SEEDS = (107031, 107097, 107137)
MODEL_SHA256 = "d23726b901d7616a1253299fefddf7e0191df1e531c762d322c4a12cffc030d1"
FIT_COMMIT = "ec9163936a5f083d4346495a97a40050809bcc85"
FIDUCIAL = "fid_flat"
SCENARIOS = {
    f"{norm}_{slope}": {"log10_fesc10": log_f, "alpha_esc": alpha}
    for norm, log_f in (("low", -1.52), ("fid", -1.22), ("high", -0.92))
    for slope, alpha in (("falling", -0.5), ("flat", 0.0), ("rising", 0.5))
}
