# First-wall DeepONet surrogate

Learn steady Eurofer wall temperatures from channel geometry, helium mass flow
per hole and uniform top surface heat flux. This is a separate study derived
from `DeepONet_Breeder_Study`; the existing studies remain independent.

## Study definition

| Quantity | Value |
|---|---|
| Eurofer conductivity | 28.3 W/(m K), constant |
| Helium density, viscosity | 6.6026 kg/m³; 3.13e-5 Pa s |
| Helium heat capacity, conductivity | 5188.8 J/(kg K); 0.24867 W/(m K) |
| Helium bulk temperature | 300 K, prescribed |
| Mass flow | 0.01–0.1 kg/s **per hole** |
| Top heat flux | 0.2–0.5 MW/m², entered as 200000–500000 W/m² |
| Convection | Smooth Darcy Colebrook + Gnielinski; Re > 3000 |
| Plate | 36 × 21 mm; other outer edges adiabatic |
| Circle diameter | 8–14 mm |
| Rounded rectangle | Width 8–14 mm; height 6–12 mm; radius **1 mm** |
| FE/grid | H1 order 2, maxh 0.8 mm; Cartesian grid 128 × 96 |

Flow is along the channel axis. This is a 2D solid-conduction model with
per-hole convection; helium bulk temperature and material properties are
prescribed rather than solved along a channel. The friction factor is Darcy.
For noncircular channels the correlation uses hydraulic diameter 4A/P.
Mesh, SDF and hydraulic measurements use the same polygonal boundary.

Train, validate and ID-test on **single circles and single rounded rectangles**.
The separate OOD test has **two circles or two rounded rectangles**, with wall
clearance and inter-hole gaps enforced. Mixed-family cases are rejected.
Every hole receives the same specified mass flow; two-hole total flow is twice
the model's mass-flow input. Different dimensions can produce different h.

Default data: 800 training + 50 validation + 50 ID-test cases per family,
plus 50 two-hole OOD cases per family: 1900 thermal cases altogether.
Each case is one geometry–flow–flux combination. Training uses nested Halton
prefixes; independent LHS designs provide holdouts, with reserves for rejected
placements. OOD fields never fit normalization or select a model.

## Model and procedure

The branch receives the full SDF plus normalized mass flow and heat flux
(12290 features at the default grid). The trunk receives normalized x, y and
local SDF (3 features). A branch–trunk inner product and scalar bias predict
normalized temperature. There is no SIREN trunk in this version.

**Tanh, GELU, SiLU and ReLU** each use the original 25-cell grid: hidden depths
2/4/6/8/10 and widths 10/20/40/80/160, latent dimension 128, tuning seed 123,
200 cases per family, at most 2000 epochs. LR candidates are 0.0003, 0.001,
0.003. Checkpoints use lowest validation masked MSE; configuration selection
uses validation mean-case relative L2 in Kelvin. ID and OOD tests are excluded
from selection.

Final sizes are 50/100/200/400/800 per family, each with seeds
321/777/2026/31415/27182 and at most 5000 epochs. The original Adam,
ReduceLROnPlateau, gradient clipping, early stopping and exact RNG resume
procedure are retained. An optional seed-123 final baseline is separate from
its shorter tuning runs. Reports keep that baseline out of comparison-seed
means and sample standard deviations.

## Run locally

Use the same dependencies as the existing study (requirements.txt). Start a
fresh process for FE generation and for Torch training, particularly on Windows
where their native OpenMP runtimes can conflict.

```bash
cp docs/manual/study.example.json study.json
python run.py config --config study.json
python run.py smoke --device cpu
python run.py generate --config study.json
python run.py generate-ood --config study.json
python run.py preview --config study.json --split test
python run.py preview --config study.json --split ood
python run.py mesh-check --config study.json
```

On PowerShell, use `Copy-Item docs/manual/study.example.json study.json` for
the first command. A default local study.json is already provided but ignored
by Git. The example file is the tracked configuration to copy after cloning.
Run commands from this study's root directory.

## Run on Sunbird

**Run from scratch.** Use Option A in the Sunbird command guide to clone the
repository on your project scratch space, set your Slurm allocation, and create
a standalone CUDA environment. The guide checks the environment, generates the
FE datasets and submits the tuning, training and reporting jobs. Share the Git
commit hash and any customized `study.json` to reproduce a particular setup.
[Sunbird command guide](docs/manual/commands_sunbird.txt)

**Reuse an existing environment.** Option B shows how to use a working CUDA
environment, including one from the Breeder study.

## Code and outputs

- `src/fem`: convection, outlines/SDF, steady FE solution and heat-balance check.
- `src/data`: joint sampling, reusable FE caches, validated frozen splits.
- `src/models` and `src/training`: DeepONet, tuning, training, resume and scaling.
- `src/analysis`: ID/OOD metrics, operating-input errors, prediction maps,
  activation/seed/size comparisons and benchmark timings.
- `jobs/sunbird`: the original environment/runtime-aware CPU and GPU launchers.

Generated datasets are in `data/`; checkpoints, logs, metrics and reports are
in separate subdirectories of `outputs/`, tagged with the data identity.
Each case stores its operating conditions and per-hole A, P, Dh, Re, Pr, f,
Nu and h. Caches include geometry, operating conditions and physical/numerical
settings. Dataset and checkpoint hashes prevent incompatible reuse.
Temperature and operating-input scales come from the maximum training pool;
SDF statistics come from the selected training prefix, as in the original.
All test evaluations use saved checkpoint normalization.

Reports use CSV/JSON and PNG/PDF. They include Kelvin relative L2, temperature-
rise relative L2, RMSE and peak-temperature error, separately for ID and OOD.
The optional data-prediction report compares per-size best/worst cases and
fixed smallest-size cases across all sizes. Selection is descriptive after
training, not a model-selection criterion.

The **N=50 and N=200 test-extremes report** picks the seed at each size
by saved validation relative L2, among the configured scaling seeds. It uses
the selected activation, architecture and LR from tuning. For each size it
takes the best and worst Cartesian test case in each ID/OOD geometry family.
It renders four-panel contours on the Cartesian grid and directly at the saved
FE vertices. Each figure and metrics row includes the operating inputs.
The circle and rounded-rectangle sampling plots show the training prefixes,
test points and highlighted cases. See the Sunbird command guide for the
GPU evaluate and CPU figures steps. Output is under
`outputs/reports/<case-tag>/test_extremes/N0050_N0200/`.

## Reference-flux scaling study

Use `--reference-flux` for a separate scaling run on the existing FE data. The
branch receives the SDF and mass flow. The network predicts the temperature rise
at a reference flux of 350,000 W/m². At each query point the model scales that
rise by the actual-to-reference flux ratio and adds the coolant temperature.
The fixed conductivity, per-case convection coefficients and prescribed bulk coolant
temperature make this scaling exact for the FE model at fixed geometry and flow.

Both models train and select checkpoints using the same masked error on the
reconstructed case temperatures. The reference-flux runs use the original
validation-selected hyperparameters and training prefixes. Their names start
with `scale_deeponet_ref_flux_`.

Step 8 in the Sunbird guide runs the five matched seeds at **N=200 per family**,
compares RMSE, peak-temperature error and relative L2 on the same ID and OOD
cases, and optionally produces Cartesian and direct FE contours. Find paired
comparison tables under `outputs/reports/<case-tag>/reference_flux/comparison/N0200/`.
[Sunbird command guide](docs/manual/commands_sunbird.txt)

## Verification and GitHub

```bash
python tests/run_all.py
```

This runs isolated FE/ML checks and a tiny complete four-activation study,
including LR selection, six size/seed models, ID/OOD reports, baseline-123
comparisons, field figures, checkpoint resume and benchmark. These are software
checks, not production accuracy results. Use mesh-check before the full study
and inspect its refinement differences against your accuracy requirements.

Data, trained weights, environments, local study.json and verification outputs
are ignored by Git. Upload source, examples, documentation, launchers and
license to your new repository. No existing Git remote or history is copied.
See [ATTRIBUTION.md](ATTRIBUTION.md) for origin and license information.
