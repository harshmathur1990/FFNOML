import json
import numpy as np
import os


def _build_split_tag(split_dict):
    parts = []

    for sim in sorted(split_dict):
        snaps = "-".join(sorted(split_dict[sim], key=str))
        parts.append(f"{sim}_{snaps}")

    return "__".join(parts)


def _active_atoms_tag(active_atoms):
    return "-".join(active_atoms)


def _dataset_filename(split_name, split_dict, patch, stride, active_atoms):
    split_tag = _build_split_tag(split_dict)
    atoms_tag = _active_atoms_tag(active_atoms)
    return f"3D_sim_{split_name}_{split_tag}_atoms{atoms_tag}_target-lognlte_patch{patch}_stride{stride}.hdf5"


def build_multi3d_entries(split_dict):

    data = []

    for sim, snaps in split_dict.items():

        base = SIMULATIONS[sim]["base_path"]

        for snap in snaps:

            if snap not in SIMULATIONS[sim]["snaps"]:
                raise ValueError(
                    f"{snap} not listed in SIMULATIONS[{sim}]"
                )

            entry = {
                "SIM": sim,
                "SNAP": snap,
                "MULTI3D_PATHS": [],
                "MULTI3D_ATMOS": f"{base}/{snap}/atm3d",
                "MESH": f"{base}/{snap}/mesh",
            }

            for atom in ACTIVE_ATOMS:
                atom_dir = ATOM_CONFIG[atom]["subdir"]

                entry["MULTI3D_PATHS"].append(
                    f"{base}/{snap}/{atom_dir}"
                )

            data.append(entry)

    return data


# The root of the source data, DATA_DIR/bifrost_data/<simulation>/<snapshot>/: FFNOML_DATA_DIR, else data/ in the
# directory Python starts in
DATA_DIR = os.path.join(os.environ.get("FFNOML_DATA_DIR") or os.path.abspath("data"), "")

# FFNOML_PACKED_DATA names a ffno/packed_data.py file: the build, the solving sets and the population scoring then read the
# snapshots from it instead of DATA_DIR/bifrost_data
PACKED_DATA = os.environ.get("FFNOML_PACKED_DATA") or None

# Keep permanent source data and disposable run files independent.  Batch
# scripts set FFNOML_RUN_DIR to the directory from which the job is submitted.
# Outside Slurm, the repository remains the default for backwards compatibility.
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository, above ffno/
RUN_DIR = os.path.abspath(os.environ.get("FFNOML_RUN_DIR", PROJECT_DIR))

# Backwards-compatible name used by plotting and Julia-side utilities.
PRED_DIR = DATA_DIR

SIMULATIONS = {
    "en024048_hion": {
        "base_path": DATA_DIR + "bifrost_data/en024048_hion",
        "snaps": ["385", "386", "465", "700"],
    },
    "nw012023": {
        "base_path": DATA_DIR + "bifrost_data/nw012023",
        "snaps": ["1050", "1120", "915", "940"],
    },
    "ch012012_hion": {
        "base_path": DATA_DIR + "bifrost_data/ch012012_hion",
        "snaps": ["759", "834", "910", "984"]
    },
    "ch012006": {
        "base_path": DATA_DIR + "bifrost_data/ch012006",
        "snaps": ["795", "820", "836", "849"]
    },
    "qs006003_sap": {
        "base_path": DATA_DIR + "bifrost_data/qs006003_sap",
        "snaps": ["1100", "1297", "689", "900"]
    },
    "ch024031_by200bz005": {
        "base_path": DATA_DIR + "bifrost_data/ch024031_by200bz005",
        "snaps": ["450"]
    },
    "en024031_by100_helium": {
        "base_path": DATA_DIR + "bifrost_data/en024031_by100_helium",
        "snaps": ["109"]
    },
    # half-resolution (252 x 252) runs; s0957 is the test snapshot, never trained or validated on
    "cbh24": {
        "base_path": DATA_DIR + "bifrost_data/cbh24",
        "snaps": ["s0910", "s0928", "s0957", "s0955_half", "s0959_half"]
    },
    # the paper's out-of-family simulations, trained on for real inversions (not the paper model): H I from Viggo
    # Hansteen's Multi3D runs (nw072100_alt 560, 700; sw072050 70 at every second column), Ca II from the
    # subgrid runs of the paper (s481, 695sub3: every third column; 70sub5: every fifth)
    "nw072100_alt": {
        "base_path": DATA_DIR + "bifrost_data/nw072100_alt",
        "snaps": ["560", "700"]
    },
    "nw072100": {
        "base_path": DATA_DIR + "bifrost_data/nw072100",
        "snaps": ["s481", "695sub3"]
    },
    "sw072050": {
        "base_path": DATA_DIR + "bifrost_data/sw072050",
        "snaps": ["70", "70sub5"]
    }
}

TRAIN_SPLIT = {
    "en024048_hion": ["465"],
    "nw012023": ["915"],
    "ch012012_hion": ["910"],
    "ch012006": ["836"],
    "qs006003_sap": ["689"],
    "cbh24": ["s0910"]
}

VAL_SPLIT = {
    "en024048_hion": ["700"],
    "nw012023": ["940"],
    "ch012012_hion": ["984"],
    "ch012006": ["849"],
    "qs006003_sap": ["900"],
    "cbh24": ["s0928"]
}

# FFNOML_TRAIN_SPLIT and FFNOML_VAL_SPLIT (JSON, {"sim": ["snap", ...]}) override the splits for scripted experiments
if os.environ.get("FFNOML_TRAIN_SPLIT"):
    TRAIN_SPLIT = json.loads(os.environ["FFNOML_TRAIN_SPLIT"])
if os.environ.get("FFNOML_VAL_SPLIT"):
    VAL_SPLIT = json.loads(os.environ["FFNOML_VAL_SPLIT"])

# VAL_SPLIT = {
#     "en024048_hion": ["385"],
#     "nw012023": ["1050"],
#     "ch024031_by200bz005": ["450"],
#     "en024031_by100_helium": ["109"]
# }


ATOM_CONFIG = {
    "H": {
        "subdir": "H",

        "lines": np.array(
            [(0,1),(0,2),(0,3),(0,4),
             (1,2),(1,3),(1,4),
             (2,3),(2,4),(3,4)],
            dtype=np.float32
        ),

        "wave": np.array(
            [1215.6701,1025.7220,972.53650,949.74287,
             6562.79,4861.35,4340.472,
             18750,12820,40510],
            dtype=np.float32
        ),

        "chi": np.array([
            1.6339941854018686e-18,
            1.936585907218822e-18,
            2.0424878450955273e-18,
            2.091506177644877e-18,
            2.1802152677122893e-18
        ], dtype=np.float32),

        "levels": 6,

        # level-fraction head: the reference total is rho / 2.2697e-24 g,
        # MULTI3D's H total in most simulations; the head's total correction learns the rest (-0.02 dex in the _hion
        # simulations, down to -0.5 dex below log T = 3.7, and the readnh = 0 artefacts)
        "log10_particle_mass": float(np.log10(2.2697e-27)),  # kg

        # MULTI3D's atom data (out_par of the training runs), for the level-fraction head's departure coefficients:
        # MULTI3D's LTE level fractions from these, T and ne reproduce its nstar
        "multi3d_lte": dict(g=[2.0, 8.0, 18.0, 32.0, 50.0, 1.0], ion=[1, 1, 1, 1, 1, 2],
                            ev=[0.0, 10.198673740091325, 12.087318311066094, 12.748311674749516, 13.054262568222963,
                                13.60794573029334]),
    },

    "CA": {
        "subdir": "CA",

        "lines": np.array(
            [(0,3),(0,4),(1,3),(1,4),(2,4)],
            dtype=np.float32
        ),

        "wave": np.array(
            [3968.47,3933.66,8662.14,8498.02,8542.09],
            dtype=np.float32
        ),

        "chi": np.array([
            2.7115478588655445e-19,
            2.7235960502783243e-19,
            5.004162033597224e-19,
            5.048445871090645e-19,
            1.902059054757628e-18
        ], dtype=np.float32),

        "levels": 6,

        # MULTI3D's Ca total is rho / 1.0375e-18 g in every labelled snapshot
        "log10_particle_mass": float(np.log10(1.0375e-21)),  # kg

        "multi3d_lte": dict(g=[2.0, 4.0, 6.0, 2.0, 4.0, 1.0], ion=[2, 2, 2, 2, 2, 3],
                            ev=[0.0, 1.69242903005873, 1.6999489817497997, 3.12337806212316, 3.151018087686871,
                                11.87181686885173]),
    }
}

# FFNOML_ACTIVE_ATOMS (comma-separated) and FFNOML_NUM_EPOCHS override these for scripted experiments
ACTIVE_ATOMS = os.environ.get("FFNOML_ACTIVE_ATOMS", "H").split(",")
MULTI3D_TRAIN_DATA = build_multi3d_entries(TRAIN_SPLIT)
MULTI3D_VAL_DATA   = build_multi3d_entries(VAL_SPLIT)

atom_names = ACTIVE_ATOMS
lines = [ATOM_CONFIG[a]["lines"] for a in ACTIVE_ATOMS]
wave  = [ATOM_CONFIG[a]["wave"]  for a in ACTIVE_ATOMS]
chi   = [ATOM_CONFIG[a]["chi"]   for a in ACTIVE_ATOMS]
levels = [ATOM_CONFIG[a]["levels"]   for a in ACTIVE_ATOMS]
ions = [ATOM_CONFIG[a]["multi3d_lte"]["ion"] for a in ACTIVE_ATOMS]

MULTI3D_PRED_DATA = [
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/en024048_hion/385/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/en024048_hion/385/mesh",
        "NAME": "en024048_hion_385"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/nw012023/1050/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/nw012023/1050/mesh",
        "NAME": "nw012023_1050"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/ch024031_by200bz005/450/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/ch024031_by200bz005/450/mesh",
        "NAME": "ch024031_by200bz005_450"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/en024031_by100_helium/109/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/en024031_by100_helium/109/mesh",
        "NAME": "en024031_by100_helium_109"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/en024048_hion_504/385/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/en024048_hion_504/385/mesh",
        "NAME": "en024048_hion_504_385"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/nw012023_512/1050/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/nw012023_512/1050/mesh",
        "NAME": "nw012023_512_1050"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/ch024031_by200bz005_768/450/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/ch024031_by200bz005_768/450/mesh",
        "NAME": "ch024031_by200bz005_768_450"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/en024031_by100_helium_768/109/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/en024031_by100_helium_768/109/mesh",
        "NAME": "en024031_by100_helium_768_109"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/ar098192/270000/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/ar098192/270000/mesh",
        "NAME": "ar098192_270000"
    },
    {
        "MULTI3D_ATMOS": DATA_DIR + "bifrost_data/cbh24/s0957/atm3d",
        "MESH":  DATA_DIR + "bifrost_data/cbh24/s0957/mesh",
        "NAME": "cbh24_s0957"
    }
]

MULTI_GPU = True

MODEL = "FFNO3D"

# The final (zaug) model, H and Ca II alike (FFNOMLTrainingWeights/zaug, FFNOML-Paper-Scripts learning_curve.ini final66_fno_l004{,_ca}_zaug):
# width 96, the height operator (HeightSpectralConv) with its l004p scales, the level-fraction head. The only model
# this branch builds; the paper model loads only with FFNOML main.
MODEL_CONFIG = dict(
    in_channels=6,
    out_channels=6,
    width=96,
    n_layers=4,
    dropout=0.0,
    spec_dropout=0.08,
    vertical_dropout=0.08,
    spec_dropout_layers=[0, 1, 2, 3],
    vertical_dropout_layers=[0, 1, 2, 3],
    hidden_spectral=128,
    hidden_vertical=128,
    checkpoint_blocks=True,
    freq_mix_rank=8,
    z_reference_length=40.0,
    z_min_wavelength=0.04,
    z_feature_wavelength=0.3,
)
# Switches of earlier architectures, now fixed: an older FFNOML_MODEL_CONFIG (e.g. a run's experiment.env) may still
# name them with the final model's values; any other value asks for a model this branch no longer has.
_FIXED_SWITCHES = {"vertical_operator": True, "open_side_paths": True, "z_column_cutoff": True, "z_spectral_modes": 0}
# FFNOML_MODEL_CONFIG (JSON, {"width": 48, ...}) overrides MODEL_CONFIG entries for scripted experiments
if os.environ.get("FFNOML_MODEL_CONFIG"):
    _overrides = json.loads(os.environ["FFNOML_MODEL_CONFIG"])
    for _key, _value in _FIXED_SWITCHES.items():
        if _key in _overrides and _overrides.pop(_key) != _value:
            raise ValueError(f"FFNOML_MODEL_CONFIG {_key}={_value!r} is the only setting this branch supports "
                             f"(the final model); older models load with FFNOML main")
    MODEL_CONFIG.update(_overrides)
if os.environ.get("FFNOML_OUTPUT_MODE", "level_fraction") != "level_fraction":
    raise ValueError("FFNOML_OUTPUT_MODE: this branch has only the level-fraction head; the log_population head (the "
                     "paper model) loads with FFNOML main")
MODEL_CONFIG["species"] = [
    {k: ATOM_CONFIG[a][k] for k in ("levels", "log10_particle_mass", "multi3d_lte")} for a in ACTIVE_ATOMS
]

atoms_tag = _active_atoms_tag(ACTIVE_ATOMS)

IODIR = os.path.join(RUN_DIR, "IO") + os.sep

MODEL_DIR = os.path.join(
    RUN_DIR,
    f"training_{MODEL}_zscale_expand_lognlte",
) + os.sep
MODEL_FILE = MODEL_DIR + f"3D_sim_train_{atoms_tag}.pt"

for pred_atmos in MULTI3D_PRED_DATA:
    name_parts = pred_atmos["NAME"].split("_")
    pred_atmos["SIM_NAME"] = "_".join(name_parts[:-1])
    pred_atmos["SNAP"] = name_parts[-1]
    pred_atmos["TRAIN_DIR"] = MODEL_DIR.rstrip("/")

EXPAND_FROM_CHECKPOINT = f"training_FFNO3D_zscale_lognlte/3D_sim_train_{atoms_tag}.pt"
ZERO_INIT_NEW_BLOCKS = True
FORCE_EXPAND_VALIDATION_BASELINE = True


DEBUG_LOSS = False
# FFNOML_LAM_TOTAL weighs the loss on each species' total, |log10 sum of levels pred - true| (loss/nlte_composite_loss.py)
LAM_TOTAL = float(os.environ.get("FFNOML_LAM_TOTAL", 0.3))     # the final (zaug) model
# FFNOML_LAM_RATIO weighs |log10 n_u/n_l pred - true| over every line of the atom (the line source functions) and
# FFNOML_LAM_ION |log10 N_k/N_k+1 pred - true| over adjacent ionisation stages (the ionisation balance), in the same units
LAM_RATIO = float(os.environ.get("FFNOML_LAM_RATIO", 0.0))
LAM_ION = float(os.environ.get("FFNOML_LAM_ION", 0.0))
DEBUG_DIST_INFERENCE = False

# Dataset Params
PATCH=40
STRIDE=20
# FFNOML_CROP > 0 trains on a random CROP x CROP window of each patch, and validates on its centre window (small GPUs)
CROP = int(os.environ.get("FFNOML_CROP", 0))
# FFNOML_AUGMENT_Z=1 adds to every training and validation patch a copy cut to a random window of its levels and one cut
# to a random uneven selection of them, each of at least FFNOML_AUGMENT_Z_MIN_DEPTH levels, drawn again every epoch in
# training (ffno/data/dataset.py ZAugmentDataset); the stored patches are all kept
AUGMENT_Z = os.environ.get("FFNOML_AUGMENT_Z", "0") == "1"
AUGMENT_Z_MIN_DEPTH = int(os.environ.get("FFNOML_AUGMENT_Z_MIN_DEPTH", 16))
SCALES=(1,2,3,4,5,6,7,8)

TRAIN_FILE = os.path.join(
    IODIR,
    _dataset_filename("train", TRAIN_SPLIT, PATCH, STRIDE, ACTIVE_ATOMS),
)
TEST_FILE = os.path.join(
    IODIR,
    _dataset_filename("test", VAL_SPLIT, PATCH, STRIDE, ACTIVE_ATOMS),
)


# Training Params
NUM_EPOCHS = int(os.environ.get("FFNOML_NUM_EPOCHS", 400))
BATCH_SIZE = 1
LEARNING_RATE = 1e-3
MIN_LEARNING_RATE = 1e-8
RESUME_LAST_EPOCH = 0
# FFNOML_RESUME_LR overrides the learning rate a --bestpath restart starts its cosine schedule from
RESUME_LAST_LEARNING_RATE = float(os.environ.get("FFNOML_RESUME_LR", 5e-5))
WEIGHT_DECAY = 3e-4
NUM_WORKERS = 8
PIN_MEMORY = True
GRAD_CLIP = 1.0
DEVICE = "cuda"
# FFNOML_PATIENCE overrides the early-stopping patience (epochs without a validation improvement) for scripted experiments
PATIENCE = int(os.environ.get("FFNOML_PATIENCE", 50))
MIN_DELTA = 5e-5
DATASET_TYPE = "patch"
# FFNOML_TRAINSELECT < 1 trains each epoch on that fraction of the patches, drawn again every epoch
TRAINSELECT = float(os.environ.get("FFNOML_TRAINSELECT", 1))
TRAINSELECT_SEED = 12345
USE_COSINE = True
LOAD_EARLIER_VAL = True

# Prediction params
CUDA = DEVICE == "cuda"
TILED = True

TENSOR_SCALE = 1.0
