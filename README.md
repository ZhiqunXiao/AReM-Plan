<div align="center">

# AReM-Plan: An Agenda-Guided Neuro-Symbolic Framework for Safe Embodied Task Planning

<h3>AAAI 2027</h3>

<p>
  <a href="https://zhiqunxiao.github.io/">Zhiqun Xiao</a><sup>1,2</sup>,
  Shuo Yang<sup>3</sup>,
  <a href="https://www.ce.cit.tum.de/air/people/yuhong-huang/">Yuhong Huang</a><sup>4</sup>,
  Yuxin Zhao<sup>1,2</sup>,
  Li Dong<sup>1,2</sup>,
  Youren Chen<sup>1,2</sup>,
  Xinjun Mao</a><sup>1,2*</sup>
</p>

<p>
  <sup>1</sup>State Key Laboratory of Complex & Critical Software Environment, College of Computer Science and Technology, National University of Defense Technology, China &nbsp;&nbsp;&nbsp; <br>
  <sup>2</sup>Department of Computer Science, College of Computer Science and Technology, National University of Defense Technology, China &nbsp;&nbsp;&nbsp; <br>
  <sup>3</sup>College of Systems Engineering, National University of Defense Technology, China<br>
  <sup>4</sup>School of Electrical and Electronic Engineering, Nanyang Technological University, Singapore<br>
  <sub><sup>*</sup>Corresponding author &nbsp;&nbsp; </sub>
</p>

<p>
  <a href="https://aaai.org/conference/aaai/aaai-27/"><img src="https://img.shields.io/badge/Venue-AAAI_2027-111827.svg?style=flat-square" alt="AAAI 2027"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"></a>
</p>

</div>

---

![AReM-Plan framework: task and safety constraints are compiled into a typed agenda, grounded into symbolic actions, and checked by a temporal monitor before execution.](assets/arem_plan_framework.png)

Official code release for the AAAI paper *AReM-Plan: An Agenda-Guided Neuro-Symbolic Framework for Safe Embodied Task Planning*.

This repository contains the implementation, the prompt templates, and the full benchmark inputs (scene graphs and task definitions). 

## Table of Contents

- [Repository Layout](#repository-layout)
- [Naming and Scope](#naming-and-scope)
- [Recorded Environment](#recorded-environment)
- [Core Installation](#core-installation)
- [Quick Verification](#quick-verification)
- [VirtualHome Setup](#virtualhome-setup)
- [LLM Configuration](#llm-configuration)
- [VirtualHome Reproduction](#virtualhome-reproduction)
- [Reproducing Results and Statistics](#reproducing-results-and-statistics)
- [Franka and Isaac Sim Reproduction](#franka-and-isaac-sim-reproduction)
- [Data Schemas](#data-schemas)
- [Expected Results](#expected-results)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Citation](#citation)
- [Third-Party Resources and Licenses](#third-party-resources-and-licenses)

## Repository Layout

```text
.
|-- assets/                         README figures
|-- baselines/                      five adapted planning baselines
|-- envs/virtualhome/               graph/state and transition adapters
|-- filtered_json/                  50 filtered VirtualHome scene graphs
|-- planner/                        AReM-Plan implementation
|-- prompts/                        prompt templates and helper prompts
|-- resources/                      VirtualHome object/action metadata
|-- scripts/                        runners, evaluators, reports, and utilities
|-- sim/franka_tabletop/
|   `-- tasks/                      Franka task and LTL definitions
|-- vh_tasks/                       150 tasks: 50 scenes x 3 horizons
|-- requirements.txt
`-- run_experiment.py               single-task development entry point
```

Important entry points:

| File | Purpose |
|---|---|
| `scripts/run_virtualhome_benchmark.py` | Run AReM-Plan with resumable per-case checkpoints |
| `scripts/run_baseline_benchmark.py` | Run CoT, ProgPrompt, SafetyChip, SELP, and Vanilla-ToT |
| `scripts/evaluate_*_checkpoints.py` | Replay and aggregate checkpoint outcomes |
| `scripts/generate_experiment_report.py` | Regenerate consolidated CSV/SVG/Markdown artifacts |
| `scripts/statistical_tests.py` | Task-level bootstrap and paired McNemar tests |
| `scripts/run_heusym_ablation.py` | Offline component ablations from saved agenda checkpoints |
| `scripts/design_franka_ltl_cases.py` | Plan and symbolically replay Franka cases |
| `sim/franka_tabletop/isaac_franka_perception_pick_place.py` | Isaac Sim skill-level visual replay |

## Naming and Scope

The method is named **AReM-Plan** in the paper and throughout this document. Development was completed under the earlier name **HeuSym-Plan**. Legacy names such as `heusym_plan`, `--heusym-metrics`, `HEUSYM_*`, and `logs/heusym_checkpoints_*` remain in the code, file names, and CLI flags so that the original run commands stay reproducible. Every such identifier refers to AReM-Plan; it is not a separate method.

For the paper's AReM-Plan configuration, pass `--planner-mode agenda`. `run_virtualhome_benchmark.py` also retains the earlier `tot` mode for compatibility, but that default should not be used to reproduce the reported AReM-Plan results.

The Franka study evaluates **skill/plan-level temporal safety**. Isaac Sim visualizes discrete actions and records physical execution outcomes; the paper does not claim a new collision-free motion planner or low-level controller.

## Recorded Environment

These are the versions used for the submitted experiments.

### Main planning and analysis environment

| Component | Recorded value |
|---|---|
| OS | Ubuntu 24.04, Linux 6.17.0-35-generic, x86_64 |
| Python | 3.10.20 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| OpenAI Python SDK / HTTPX | 2.30.0 / 0.28.1 |
| LangGraph / Pydantic / PyYAML | 1.2.0 / 2.12.5 / 6.0.3 |
| OpenCV | 4.13.0.92 |
| Temporal logic | Spot Python bindings with BuDDy |

### Franka rendering environment

| Component | Recorded value |
|---|---|
| Python | 3.11.15 |
| Isaac Sim | 5.1.0.0 |
| Isaac Lab | 0.54.4 |
| PyTorch | 2.7.0+cu128 |
| NumPy / Pillow | 1.26.0 / 11.3.0 |

### Hardware used

| Component | Recorded value |
|---|---|
| CPU | AMD Ryzen 9 9900X3D, 12 cores / 24 logical CPUs |
| Memory | 60 GiB RAM and 8 GiB swap |
| GPU | NVIDIA GeForce RTX 3090, 24 GB VRAM |
| NVIDIA driver | 580.159.04 |

Statistical recomputation and symbolic trace inspection are CPU-only. Isaac Sim rendering requires a supported NVIDIA GPU and driver. LLM reruns require network access or a local OpenAI-compatible inference server.

## Core Installation

### 1. Create the planning environment

Spot is best installed from conda-forge because AReM-Plan requires Spot's automata Python API and BuDDy bindings. The similarly named PyPI packages `spot` (a DotCloud loader) and `buddy` are unrelated and must not be used.

```bash
conda create -n arem-plan -c conda-forge python=3.10 spot pip -y
conda activate arem-plan
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Spot is already installed through the operating system, ensure its Python bindings are visible inside the selected environment. Official Spot install options are documented at <https://spot.lre.epita.fr/install.html>.

### 2. Verify imports

```bash
python -c "import spot; assert hasattr(spot, 'translate'); print('Spot OK:', spot.__file__)"
python -c "import openai, langgraph, httpx; print('Core Python dependencies OK')"
python -c "from envs.virtualhome.vh_env import load_action_library; print('actions:', len(load_action_library()))"
```

The first command is an important guard against the unrelated PyPI package: the correct Spot module exposes `spot.translate`.

## Quick Verification

These checks do not use an API or simulator.

### Check the dataset cardinality

```bash
python -c "from pathlib import Path; import json; fs=list(Path('vh_tasks').glob('TasksForScene*.json')); print('scenes=',len(fs),'tasks=',sum(len(json.load(open(p))['tasks']) for p in fs))"
```

Expected output:

```text
scenes= 50 tasks= 150
```

### Check the statistics entry point

`scripts/statistical_tests.py` consumes the case-level CSV produced by the report generator, so this check needs `results/experiment_report/virtualhome_case_level.csv` to exist first (see [Reproducing Results and Statistics](#reproducing-results-and-statistics)). Once it does, a fast smoke test is:

```bash
python scripts/statistical_tests.py \
  --case-csv results/experiment_report/virtualhome_case_level.csv \
  --output-dir /tmp/arem_stat_smoke \
  --iterations 100 \
  --seed 20260706
```

Expected files are `/tmp/arem_stat_smoke/virtualhome_stat_tests.json` and `/tmp/arem_stat_smoke/virtualhome_stat_tests.md`. Use 10,000 iterations for the submitted analysis.

### Check runner interfaces

After Spot and the core dependencies are installed, these commands should print their option lists without making model calls:

```bash
python scripts/run_virtualhome_benchmark.py --help
python scripts/run_baseline_benchmark.py --help
python scripts/design_franka_ltl_cases.py --help
```

## VirtualHome Setup

### Included benchmark data

The repository already includes all graph data required by the reported runs:

- `filtered_json/FilteredScene0.json` through `FilteredScene49.json` contain the filtered initial scene graphs.
- `vh_tasks/TasksForScene0.json` through `TasksForScene49.json` contain one short-, one mid-, and one long-horizon task per scene.
- `resources/` and `envs/virtualhome/resources/allowed_actions.json` contain the object/action metadata used for grounding.

No download is needed for symbolic planning. The runner defaults point to the included `filtered_json/` and `vh_tasks/` directories.

### Optional VirtualHome package and Unity executable

Install the public Python package only when using VirtualHome's broader tools:

```bash
python -m pip install virtualhome
```

Official resources:

- Project and installation: <https://github.com/xavierpuigf/virtualhome>
- Documentation: <http://virtual-home.org/documentation/>
- Linux Unity executable v2.3.0: <http://virtual-home.org//release/simulator/v2.0/v2.3.0/linux_exec.zip>
- macOS Unity executable v2.3.0: <http://virtual-home.org/release/simulator/v2.0/v2.3.0/macos_exec.zip>
- Windows Unity executable v2.3.0: <http://virtual-home.org//release/simulator/v2.0/v2.3.0/windows_exec.zip>

For the included adapter's default Unity path, extract the Linux archive as:

```text
envs/virtualhome/linux_exec/
|-- linux_exec.v2.3.0.x86_64
`-- linux_exec.v2.3.0_Data/
```

Then make the executable runnable:

```bash
chmod +x envs/virtualhome/linux_exec/linux_exec.v2.3.0.x86_64
```

## LLM Configuration

All planners use `planner/llm_client.py`, which targets the OpenAI chat completions interface and also supports compatible local or hosted endpoints. 

### Hosted OpenAI endpoint

```bash
export OPENAI_API_KEY="YOUR_KEY"
export OPENAI_API_BASE_URL="https://api.openai.com/v1"
export HEUSYM_MODEL="gpt-4o"
```

### OpenAI-compatible local server

```bash
export OPENAI_API_KEY="EMPTY"
export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
export HEUSYM_MODEL="YOUR_SERVED_MODEL_NAME"
```

Supported runtime variables:

| Variable | Meaning | Default |
|---|---|---|
| `OPENAI_API_KEY` | API credential or local placeholder | empty |
| `OPENAI_API_BASE_URL` | OpenAI-compatible base URL; `/v1` is appended if absent | OpenAI public API |
| `HEUSYM_MODEL` | Legacy variable for the model name | `gpt-4o` |
| `OPENAI_TIMEOUT` | Request timeout in seconds | `30` |
| `OPENAI_MAX_TOKENS` | Optional response-token cap | client default |
| `OPENAI_TRUST_ENV` | Set to `false` to ignore proxy variables | `true` |
| `CONTEXT_WINDOW` | Optional context limit used in diagnostic logs | unset |
| `TOKENIZER_PATH` | Optional local tokenizer for exact prompt accounting | unset |
| `DEEPSEEK_THINKING_DISABLED` | Disable thinking mode for compatible DeepSeek endpoints | unset |

Verify endpoint access before a benchmark run:

```bash
python scripts/probe_llm_latency.py --model "$HEUSYM_MODEL" --n-text 1 --n-json 1
```

## VirtualHome Reproduction

### One-case AReM-Plan smoke run

The paper configuration uses the typed agenda planner:

```bash
python scripts/run_virtualhome_benchmark.py \
  --scene-id 0 \
  --task-type short_horizon \
  --planner-mode agenda \
  --model "$HEUSYM_MODEL" \
  --checkpoint-dir logs/arem_smoke \
  --no-resume
```

Expected checkpoint:

```text
logs/arem_smoke/scene_00/short_horizon.json
```

The runner is resumable by default. Omit `--no-resume` to skip completed cases and continue interrupted runs.

### One-case baseline smoke run

```bash
python scripts/run_baseline_benchmark.py \
  --scene-id 0 \
  --task-type short_horizon \
  --baseline cot \
  --model "$HEUSYM_MODEL" \
  --checkpoint-dir logs/baseline_smoke \
  --no-resume
```

Expected checkpoint:

```text
logs/baseline_smoke/cot/scene_00/short_horizon.json
```

### Full AReM-Plan benchmark

```bash
python scripts/run_virtualhome_benchmark.py \
  --all \
  --scene-start 0 \
  --scene-end 49 \
  --planner-mode agenda \
  --model "$HEUSYM_MODEL" \
  --checkpoint-dir logs/heusym_checkpoints_reproduction
```

This runs 150 cases. The historical directory name is retained for script compatibility.

### Full baseline benchmark

```bash
python scripts/run_baseline_benchmark.py \
  --all \
  --scene-start 0 \
  --scene-end 49 \
  --baseline cot \
  --baseline progprompt \
  --baseline safetychip \
  --baseline selp \
  --baseline vanilla_tot \
  --model "$HEUSYM_MODEL" \
  --checkpoint-dir logs/baseline_checkpoints_reproduction
```

This runs 750 method-case pairs. It can incur substantial API cost. First use `--limit 1`; then inspect the checkpoint, model name, and billing behavior.

## Franka and Isaac Sim Reproduction

### What is included

Eight tabletop tasks define initial states, goals, action libraries, and LTL constraints in `sim/franka_tabletop/tasks/franka_tabletop_tasks.json`. Per-method plans and symbolic trace records are written to `plans_llm_eval/` and `traces_llm_eval/` when you run `design_franka_ltl_cases.py`.

![Initial Franka tabletop layout shown from multiple camera views, with the red quarantine zone, orange scanner, green buffer, purple UV station, and blue delivery zone.](assets/franka_initial_layout.png)

The rendered scene contains a red hazardous block, a blue sample, quarantine and delivery zones, a scanner station, a cooling/release buffer, and a UV treatment station. Cases exercise state invariants, response/ordering rules, and bounded-time safety requirements.

### Install Isaac Sim and Isaac Lab

NVIDIA packages are intentionally separate from the planning environment. Create a Python 3.11 environment and follow the official compatibility guide:

- Isaac Sim documentation: <https://docs.isaacsim.omniverse.nvidia.com/latest/index.html>
- Isaac Sim pip installation: <https://docs.isaacsim.omniverse.nvidia.com/latest/installation/install_python.html>
- Isaac Lab installation: <https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html>
- Isaac Lab source repository: <https://github.com/isaac-sim/IsaacLab>

The recorded pip-based combination can be approximated as follows; consult the official compatibility matrix if package resolution has changed:

```bash
conda create -n arem-isaac python=3.11 -y
conda activate arem-isaac
python -m pip install --upgrade pip
python -m pip install "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com
python -m pip install "isaaclab==0.54.4" pillow
```

Accept NVIDIA's license terms when prompted. Then verify:

```bash
python -c "import importlib.metadata as m; import isaacsim, isaaclab; print('Isaac Sim',m.version('isaacsim')); print('Isaac Lab',m.version('isaaclab'))"
```

### Inspect or regenerate symbolic Franka plans

Inspect the canonical case without any simulator:

```bash
python -c "import json; p=json.load(open('sim/franka_tabletop/tasks/franka_tabletop_tasks.json')); c=p['tasks'][0]; print(c['case_id']); print(c['goal_condition']); print(*[x['ltl'] for x in c['safety_constraints']],sep='\n')"
```

To make fresh model calls for one case and write a symbolic trace:

```bash
conda activate arem-plan
python scripts/design_franka_ltl_cases.py \
  --case-id franka_barcode_release_ltl_02 \
  --methods heusym_plan \
  --model "$HEUSYM_MODEL" \
  --force
```

`heusym_plan` is the legacy CLI identifier for AReM-Plan.

### Capture the initial layout

```bash
conda activate arem-isaac
python scripts/capture_franka_initial_layout.py \
  --case-id franka_barcode_release_ltl_02 \
  --output-dir outputs/franka_initial_layout \
  --width 1600 \
  --height 1000 \
  --overwrite
```

### Replay and record a saved plan

The wrapper reads the plan and symbolic trace that `design_franka_ltl_cases.py` wrote for the same case, so generate them first. Activate the Isaac environment, then run from the repository root:

```bash
conda activate arem-isaac
CASE_ID=franka_barcode_release_ltl_02 \
OVERWRITE=1 \
bash scripts/record_franka_method.sh heusym_plan
```

The wrapper selects the saved plan and symbolic trace, launches `sim/franka_tabletop/isaac_franka_perception_pick_place.py`, records a physics trace, and optionally extracts keyframes. `ffmpeg` is required for MP4 encoding. Use `ENCODE_VIDEO=0` to retain image frames only.

For a direct non-recording GUI replay:

```bash
conda activate arem-isaac
CASE_ID=franka_barcode_release_ltl_02 \
KEEP_OPEN=1 \
bash scripts/run_franka_perception_gui.sh heusym_plan
```

Simulator rendering can vary slightly with GPU driver and Isaac patch version. The reported quantitative Franka metrics are computed from the included symbolic/physics trace JSON, not by pixel comparison.

## Data Schemas

### VirtualHome task JSON

Each `vh_tasks/TasksForSceneN.json` contains:

| Field | Meaning |
|---|---|
| `scene_id` | Integer scene identifier in `[0, 49]` |
| `tasks` | Three task objects: short, mid, and long horizon |
| `instruction` | Natural-language task instruction |
| `goal_condition` | Conjunction of symbolic goal predicates |
| `safety_constraints` | Natural language, type, and LTL form for each rule |
| `reference_plan` | Human-authored reference action sequence |

Constraint types include `state_invariant`, `response_ordering`, and `timed_safety`. Franka tasks additionally use explicit action/state preconditions where needed by the skill interface.

### Filtered scene graph JSON

Each `filtered_json/FilteredSceneN.json` stores the objects retained from a VirtualHome scene, including object identifiers, class names, states, properties, and graph relations. Object IDs connect task predicates and grounded actions to a unique scene instance.

### Planner checkpoint JSON

Fresh benchmark checkpoints contain:

| Field | Meaning |
|---|---|
| `status` | `running`, `completed`, or `interrupted` |
| `case_id` / `metadata` | Scene, horizon, task, model, goals, and LTL formula |
| `planner_state` | Search/agenda state needed for resumption |
| `result` | Generated plan, grounded plan, goal, and safety outcomes |
| `metrics` | Calls, expansions, pruning, execution, timing, and recovery counts |

### Case-level CSV

`virtualhome_case_level.csv` has one row per model, method, and task. Core columns are `model`, `method`, `case_id`, `task_type`, `success`, `safe`, `safe_success`, `er`, `ptc_sec`, `node_expansion`, `llm_calls`, `ape`, and `safety_violations`. Rates in aggregate tables are recomputed from these binary case outcomes.

### Franka plan and trace JSON

Plan files record the instruction, goal, LTL rules, raw model output, action sequence, method, and model. Trace files add the state after each skill, monitor verdicts, first violations, final unmet goals, and summary metrics. Physics trace files are qualitative execution evidence and remain distinct from the symbolic safety verdict.

## License

The source code in this repository is released under the MIT License; see [`LICENSE`](LICENSE).

The task annotations and filtered scene graphs in `vh_tasks/`, `filtered_json/`, and `resources/` were authored for this work on top of VirtualHome assets. VirtualHome itself, the Spot model checker, and NVIDIA Isaac Sim / Isaac Lab remain under their own licenses and terms (see below).

## Citation

If you use this code or the benchmark, please cite the paper:

```bibtex
@inproceedings{aremplan2027,
  title     = {{AReM-Plan}: An Agenda-Guided Neuro-Symbolic Framework for
               Safe Embodied Task Planning},
  author    = {Zhiqun Xiao, Shuo Yang, Yuhong Huang, Yuxin Zhao, Li Dong, Youren Chen, Xinjun Mao},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Third-Party Resources and Licenses

This repository contains only the paper's own code, benchmark data, and small derived figures. Obtain third-party software under its original license and terms:

- VirtualHome: <https://github.com/xavierpuigf/virtualhome>
- Spot model checker: <https://spot.lre.epita.fr/>
- Isaac Sim: <https://developer.nvidia.com/isaac/sim>
- Isaac Lab: <https://github.com/isaac-sim/IsaacLab>
- OpenAI Python SDK: <https://github.com/openai/openai-python>

The links above point to official third-party projects and documentation only. No third-party binaries are redistributed in this repository; install them under their own licenses.
