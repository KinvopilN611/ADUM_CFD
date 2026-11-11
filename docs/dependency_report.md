# Module Dependency & Architecture Report

**Project**: Multi-Fidelity Bayesian Optimization & CFD Aerodynamics Platform  
**Analysis Date**: September 22, 2026  
**Scope**: 133 Python modules across root, `app/`, `modules/`, `tests/`, `tools/`, `scratch/`, and `data/`  
**Tooling**: AST-based static dependency resolver + `pyan3` (v2.8.1) + `pydeps` (v3.0.8)

---

## 1. Executive Summary & Graph Visuals

The project is transitioning from a set of ad-hoc research scripts, legacy Ansys Fluent automation tools, and a monolithic Streamlit UI towards an integrated **Multi-Fidelity Bayesian Optimization (BO) platform** driven by a modern **NiceGUI** frontend.

Currently, module imports rely heavily on runtime `sys.path` injections (`sys.path.append('modules')`, `sys.path.append('app')`), obscuring package boundaries and causing cross-tier leakage:
- **Low-level solvers** and **high-level orchestration** sit in the root directory alongside test scripts.
- Pure mathematical analysis (`richardson.py`) is buried inside the `app/` UI directory.
- Hardcoded workstation/cluster paths (`AVL_PATH`, `XFOIL_CONFIG`, `DEFAULT_CLUSTER_CONFIG`) are baked directly into the 1,729-line campaign orchestrator.
- A circular dependency exists in legacy optimization modules (`openfoam_integration.py` ⇄ `wing_optimization_main.py`).

### 1.1 Dependency Graph Artifacts
The dependency graphs have been generated and saved in DOT format:
- **Primary Clustered Graph**: `scratch/dependency_graph.dot`  
- **Pyan3 Module-Level Extraction**: `scratch/pyan_architecture.dot`

### 1.2 Active Architecture Visual (Mermaid)

```mermaid
graph TB
    subgraph UI_Layer["UI & Frontend (NiceGUI)"]
        NICEGUI["app/nicegui_app.py<br/>(Router / Shell)"]
        PAGE_MF["app/pages/mf_optim.py<br/>(Multi-Fi BO UI)"]
        PAGE_AOA["app/pages/aoa_sweep.py<br/>(AoA Sweep UI)"]
        PAGE_GCI["app/pages/gci_wizard.py<br/>(GCI Wizard UI)"]
        VIS_PLOT["app/visualization/plotter.py<br/>(Visualization)"]
        STREAMLIT["app/app.py<br/>[Legacy Streamlit Monolith]"]:::legacy
    end

    subgraph Orchestration_Layer["Workflow Orchestration"]
        MFC["multi_fidelity_campaign.py<br/>(Campaign Orchestrator & Checkpoint)"]:::godmod
    end

    subgraph Core_Layer["Core Logic & Mathematics"]
        ML["modules/CFD_machine_learning.py<br/>(Surrogate Modeling & Co-Kriging)"]:::core
        STALL["stall_detector.py<br/>(Bisection Stall Logic)"]:::core
        RICH["app/analysis/richardson.py<br/>(GCI Extrapolation Math)"]:::core
        PARAM_WING["modules/xflr5_integration/parametric_wing.py<br/>(CST & Planform Geometry)"]:::core
        GEOM_VAL["modules/parametric_CAD/geometry_validation.py<br/>(Airfoil & Wing Constraints)"]:::core
    end

    subgraph Config_Layer["Configuration & Schemas"]
        BASE_CFG["modules/baseline_loader.py<br/>(BaselineConfig Schema)"]:::config
    end

    subgraph Adapters_Layer["Adapters & External Solvers"]
        SYNTH["synthetic_benchmark.py<br/>(SyntheticSolverAdapter)"]:::adapter
        LF_EVAL["lf_evaluator.py<br/>(Low-Fi AVL+XFOIL Polar)"]:::adapter
        AVL["modules/avl_integration/avl_runner.py<br/>(AVL Subprocess)"]:::adapter
        XFOIL["xfoil_runner.py<br/>(XFOIL Subprocess)"]:::adapter
        OF_RUN["modules/openfoam_runner/runner.py<br/>(OpenFOAM Local Runner)"]:::adapter
        OF_CASE["modules/openfoam_runner/case_generator.py<br/>(Mesh & Dict Setup)"]:::adapter
        OF_SSH["modules/openfoam_runner/cluster_runner.py<br/>(Remote SSH/SLURM)"]:::adapter
        OF_EXT["modules/openfoam_runner/extractor.py<br/>(Force & Residual Parser)"]:::adapter
        OF_STL["modules/openfoam_runner/stl_geometry.py<br/>(STL Wing Exporter)"]:::adapter
    end

    %% UI to Orchestration & Solvers
    NICEGUI --> PAGE_MF
    NICEGUI --> PAGE_AOA
    NICEGUI --> PAGE_GCI
    PAGE_MF --> MFC
    PAGE_MF --> SYNTH
    PAGE_MF --> ML
    PAGE_MF --> OF_CASE
    PAGE_AOA --> OF_RUN
    PAGE_AOA --> OF_CASE
    PAGE_AOA --> OF_SSH
    PAGE_AOA --> OF_EXT
    PAGE_GCI --> RICH
    PAGE_GCI --> OF_RUN
    PAGE_GCI --> OF_CASE
    PAGE_GCI --> OF_SSH
    PAGE_GCI --> OF_EXT

    %% Legacy Streamlit Monolith Cross-Coupling
    STREAMLIT -.-> MFC
    STREAMLIT -.-> ML
    STREAMLIT -.-> OF_RUN
    STREAMLIT -.-> OF_CASE
    STREAMLIT -.-> GEOM_VAL
    STREAMLIT -.-> PARAM_WING
    STREAMLIT -.-> AVL
    STREAMLIT -.-> RICH
    STREAMLIT -.-> VIS_PLOT

    %% Orchestration to Core & Adapters
    MFC --> ML
    MFC --> LF_EVAL
    MFC --> OF_RUN
    MFC --> OF_CASE
    MFC --> BASE_CFG
    MFC --> STALL
    MFC --> GEOM_VAL
    MFC --> PARAM_WING
    MFC --> AVL

    %% Adapters Internals
    LF_EVAL --> AVL
    LF_EVAL --> XFOIL
    LF_EVAL --> PARAM_WING
    OF_RUN --> OF_CASE
    OF_RUN --> OF_SSH
    OF_RUN --> OF_EXT
    OF_CASE --> OF_STL
    GEOM_VAL --> PARAM_WING

    classDef core fill:#C8E6C9,stroke:#2E7D32,color:#1B5E20;
    classDef adapter fill:#EDE7F6,stroke:#512DA8,color:#311B92;
    classDef config fill:#FFE0B2,stroke:#E65100,color:#BF360C;
    classDef godmod fill:#FFF9C4,stroke:#F57F17,color:#E65100;
    classDef legacy fill:#FFCDD2,stroke:#C62828,color:#B71C1C,stroke-dasharray: 5 5;
```

---

## 2. Comprehensive Module Inventory

### 2.1 Active Production Architecture

| Module File | Actual Responsibility | Responsibility Category | Internal Imports (What it Imports) | Imported By (In-Degree) | External / Stdlib Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `multi_fidelity_campaign.py` | High-level orchestration of multi-fidelity Bayesian optimization campaigns, managing initial design sweeps, OpenFOAM high-fidelity evaluations, stall detection bisection, and disk checkpointing. | **Orchestration** *(God Module)* | `lf_evaluator`, `modules/CFD_machine_learning`, `modules/avl_integration/avl_runner`, `modules/baseline_loader`, `modules/openfoam_runner/case_generator`, `modules/openfoam_runner/runner`, `modules/parametric_CAD/geometry_validation`, `modules/xflr5_integration/parametric_wing`, `stall_detector` | `app/app.py`, `app/pages/mf_optim.py`, `test_imports.py` | `numpy`, `scipy`, `matplotlib`, `dataclasses`, `json`, `logging`, `time` |
| `synthetic_benchmark.py` | Offline surrogate benchmark harness providing analytical functions (Forrester 1D, Branin 2D) and a drop-in synthetic solver adapter mimicking the `MultiFidelityEvaluator` API. | **Solver Adapter / Utility** | *(None)* | `app/pages/mf_optim.py`, `test_bo_pipeline_synthetic.py` | `numpy`, `dataclasses`, `time` |
| `lf_evaluator.py` | Low-fidelity aerodynamic evaluator coupling AVL (3D induced drag and spanload) with XFOIL (2D viscous profile drag) to compute surrogate-ready wing polars. | **Solver Adapter** | `modules/avl_integration/avl_runner`, `modules/xflr5_integration/parametric_wing`, `xfoil_runner` | `multi_fidelity_campaign.py` | `numpy`, `dataclasses`, `logging` |
| `stall_detector.py` | Numerical bisection and coarse-bracket search routines for locating aerodynamic stall angle of attack and $C_{L,\max}$ along polar curves. | **Core Logic** | *(None)* | `multi_fidelity_campaign.py` | `typing`, `math` |
| `xfoil_runner.py` | Headless subprocess execution wrapper piping commands to the XFOIL binary and parsing output aerodynamic coefficients. | **Solver Adapter** | *(None)* | `lf_evaluator.py` | `subprocess`, `tempfile`, `os`, `re` |
| `modules/CFD_machine_learning.py` | Core Bayesian Optimization engine implementing Co-Kriging, multi-fidelity Gaussian Processes, adaptive $\xi$ exploration scheduling, and acquisition maximization. | **Core Logic** | *(None)* | `multi_fidelity_campaign.py`, `app/pages/mf_optim.py`, `app/app.py`, `test_bo_pipeline_synthetic.py`, + 5 legacy CAD modules | `numpy`, `scipy`, `pyDOE2`, `torch`/`gpytorch` (optional), `sklearn` (optional) |
| `modules/baseline_loader.py` | Configuration schema loader and validator for baseline aircraft reference geometries, flight conditions, and aerodynamic targets. | **Config** | *(None)* | `multi_fidelity_campaign.py`, `tests/test_baseline_loader.py`, `tests/test_baseline_integration.py` | `dataclasses`, `json`, `pathlib` |
| `modules/avl_integration/avl_runner.py` | Subprocess adapter generating input `.avl` and run scripts, executing Athena Vortex Lattice in batch mode, and extracting Trefftz drag/lift coefficients. | **Solver Adapter** | *(None)* | `multi_fidelity_campaign.py`, `lf_evaluator.py`, `app/app.py` | `subprocess`, `tempfile`, `os`, `math`, `pathlib` |
| `modules/xflr5_integration/parametric_wing.py` | Geometric wing definition class supporting CST airfoil parameterization, planform distributions (sweep, twist, dihedral), and chord calculations. | **Core Logic / Geometry** | *(None)* | `multi_fidelity_campaign.py`, `lf_evaluator.py`, `modules/parametric_CAD/geometry_validation.py`, `app/app.py`, `test_geometry_constraints.py` | `numpy`, `scipy.interpolate` |
| `modules/xflr5_integration/xflr5_runner.py` | File generator and runner for legacy XFLR5 batch polar calculations. | **Solver Adapter** | *(None)* | *(None)* | `os`, `subprocess` |
| `modules/parametric_CAD/geometry_validation.py` | Aerodynamic shape constraint checker enforcing wing thickness ratios, trailing edge closure, spanwise smoothness, and volume feasibility. | **Core Logic / Geometry** | `modules/xflr5_integration/parametric_wing` | `multi_fidelity_campaign.py`, `app/app.py`, `test_geometry_constraints.py`, + 6 legacy CAD modules | `numpy`, `dataclasses` |
| `modules/openfoam_runner/case_generator.py` | OpenFOAM case generator and mesh configuration schema (`MeshConfig`, `CaseGenerator`) generating `blockMeshDict`, `snappyHexMeshDict`, and boundary conditions. | **Solver Adapter / Config** | `modules/openfoam_runner/stl_geometry.py` | `modules/openfoam_runner/runner.py`, `app/pages/mf_optim.py`, `app/pages/aoa_sweep.py`, `app/pages/gci_wizard.py`, `multi_fidelity_campaign.py`, `app/app.py` | `numpy`, `jinja2`, `pathlib`, `dataclasses` |
| `modules/openfoam_runner/runner.py` | Execution controller for local OpenFOAM mesh and solver pipelines, including mesh hash caching and regeneration skipping logic. | **Solver Adapter** | `modules/openfoam_runner/case_generator.py`, `modules/openfoam_runner/cluster_runner.py`, `modules/openfoam_runner/extractor.py` | `multi_fidelity_campaign.py`, `app/pages/aoa_sweep.py`, `app/pages/gci_wizard.py`, `app/app.py` | `os`, `subprocess`, `shutil`, `pathlib`, `logging` |
| `modules/openfoam_runner/cluster_runner.py` | Remote HPC adapter managing SSH authentication, SFTP case transfer, SLURM job submission, and remote queue monitoring for OpenFOAM jobs. | **Solver Adapter / Infrastructure** | *(None)* | `modules/openfoam_runner/runner.py`, `app/pages/aoa_sweep.py`, `app/pages/gci_wizard.py` | `paramiko`, `scp`, `dataclasses`, `time` |
| `modules/openfoam_runner/extractor.py` | Parser extracting converged aerodynamic forces, moments, and solver residuals from OpenFOAM `postProcessing/forceCoeffs` log tables. | **Solver Adapter / Utility** | *(None)* | `modules/openfoam_runner/runner.py`, `app/pages/aoa_sweep.py`, `app/pages/gci_wizard.py` | `pandas`, `numpy`, `re`, `pathlib` |
| `modules/openfoam_runner/stl_geometry.py` | 3D surface tessellator converting parametric wing section data into ASCII/binary STL surfaces for snappyHexMesh meshing. | **Core Logic / Geometry** | *(None)* | `modules/openfoam_runner/case_generator.py` | `numpy`, `struct` |
| `app/nicegui_app.py` | Application shell, theme provider, and router mounting modern NiceGUI web pages. | **UI / Application** | `app/pages/__init__.py` *(loads pages)* | `app/run_app.py` | `nicegui`, `sys`, `pathlib` |
| `app/pages/mf_optim.py` | Interactive NiceGUI interface page for configuring, executing, checkpointing, and reviewing Multi-Fidelity Bayesian Optimization campaigns. | **UI** | `modules/CFD_machine_learning.py`, `modules/openfoam_runner/case_generator.py`, `multi_fidelity_campaign.py`, `synthetic_benchmark.py` | `app/nicegui_app.py` | `nicegui`, `plotly`, `asyncio`, `pandas` |
| `app/pages/aoa_sweep.py` | NiceGUI interface page for setting up Angle-of-Attack parametric CFD sweeps, dispatching local/remote cluster runs, and plotting polar curves. | **UI** | `modules/openfoam_runner/case_generator.py`, `modules/openfoam_runner/cluster_runner.py`, `modules/openfoam_runner/extractor.py`, `modules/openfoam_runner/runner.py` | `app/nicegui_app.py` | `nicegui`, `plotly`, `pandas` |
| `app/pages/gci_wizard.py` | Step-by-step NiceGUI wizard guiding users through Roache Grid Convergence Index (GCI) 3-mesh refinement studies and apparent order computation. | **UI** | `app/analysis/richardson.py`, `modules/openfoam_runner/case_generator.py`, `modules/openfoam_runner/cluster_runner.py`, `modules/openfoam_runner/extractor.py`, `modules/openfoam_runner/runner.py` | `app/nicegui_app.py` | `nicegui`, `plotly`, `numpy` |
| `app/analysis/richardson.py` | Pure mathematical implementation of Richardson extrapolation and Roache Grid Convergence Index calculation. | **Core Logic / Mathematics** | *(None)* | `app/pages/gci_wizard.py`, `app/app.py` | `numpy`, `math` |
| `app/visualization/plotter.py` | Chart generator producing Matplotlib/Plotly figures for residuals, polar curves, and GCI convergence bands. | **Utility / Visualization** | *(None)* | `app/app.py`, `app/app_code.py` | `matplotlib`, `plotly`, `pandas` |
| `app/components/file_browser.py` | Directory explorer component facilitating case directory and checkpoint selection in the UI. | **UI Component** | *(None)* | `app/app.py` | `os`, `pathlib` |
| `app/gui_utils.py` | Shared GUI helper routines and CSS styling utilities. | **UI Utility** | *(None)* | `app/app.py` | `streamlit` |
| `app/run_app.py` | Command-line launcher entry point for starting the web server. | **Application Launcher** | `app/nicegui_app.py` | *(None)* | `subprocess`, `sys` |

---

### 2.2 Legacy & Historic Subsystems (Archival Candidates)

| Module File | Responsibility Description | Category | Internal Imports | Imported By |
| :--- | :--- | :--- | :--- | :--- |
| `app/app.py` *(1,485 LOC)* | Deprecated monolithic Streamlit dashboard interleaving UI rendering, solver execution, and optimization logic. | **Legacy UI / God Module** | Imports 15 internal modules across core, adapters, and utilities | `test_imports.py`, `test_import_fix.py` |
| `app/app_code.py` | Legacy Streamlit helper module containing duplicate session state handlers. | **Legacy UI** | `app/automation/fluent_runner.py`, `app/extraction/data_extractor.py`, `app/journaling/journal_generator.py`, `app/visualization/plotter.py` | *(None)* |
| `app/automation/fluent_runner.py` | Legacy Ansys Fluent subprocess runner. | **Legacy Adapter (Fluent)** | *(None)* | `app/app.py`, `app/app_code.py` |
| `app/automation/output_parser.py` | Fluent output parser. | **Legacy Utility** | *(None)* | `app/app.py` |
| `app/automation/process_killer.py` | Windows process killer targeting hanging `fluent.exe` tasks. | **Legacy Utility** | *(None)* | `app/app.py` |
| `app/journaling/journal_generator.py` | Fluent `.jou` batch script template generator. | **Legacy Utility** | *(None)* | `app/app.py`, `app/app_code.py` |
| `app/extraction/data_extractor.py` | Fluent data extractor reading CSV polar exports. | **Legacy Utility** | `app/extraction/stall_detection.py` | `app/app.py`, `app/app_code.py` |
| `app/extraction/stall_detection.py` | Smoothing and derivative utility for curve-based stall detection (used by Fluent tools). | **Utility** | *(None)* | `app/extraction/data_extractor.py`, `modules/fluent_auto/*` |
| `modules/fluent_auto/*` (10 files) | Standalone Tkinter GUIs and automation scripts for Fluent execution and graphing. | **Legacy Tkinter Scripts** | `app/extraction/stall_detection.py`, internal sibling files | Sibling files in `fluent_auto/` |
| `modules/vs_auto/*` (2 files) | Visual Studio journal generator and UI automation scripts. | **Legacy Scripts** | Sibling files | Sibling files |
| `data/Aoa/*` (2 files) | Ad-hoc historical AoA sweep data scripts. | **Legacy Scripts** | *(None)* | *(None)* |
| `modules/parametric_CAD/parametric_CAD_baseline.py` | Legacy baseline CAD definition. | **Legacy CAD** | *(None)* | 9 legacy CAD scripts |
| `modules/parametric_CAD/openfoam_integration.py` | Legacy evaluator (source of circular dependency). | **Legacy Adapter** | `modules/parametric_CAD/parametric_CAD_baseline.py`, `modules/parametric_CAD/wing_optimization_main.py` | `wing_optimization_*.py` |
| `modules/parametric_CAD/wing_optimization_main.py` | Legacy single-point optimizer. | **Legacy Orchestration** | 5 CAD/BO modules | `openfoam_integration.py` |
| `modules/parametric_CAD/wing_optimization_FINAL.py` | Legacy monolithic optimizer. | **Legacy Orchestration** | 6 CAD/BO modules | *(None)* |
| `modules/parametric_CAD/wing_optimization_ULTIMATE.py` | Legacy monolithic optimizer. | **Legacy Orchestration** | 7 CAD/BO modules | *(None)* |
| `modules/parametric_CAD/robust_cfd_evaluation.py` | Legacy two-point evaluator. | **Legacy Evaluator** | 3 CAD/BO modules | Legacy optimizers |
| `modules/parametric_CAD/robust_two_point_evaluator.py`| Legacy two-point evaluator. | **Legacy Evaluator** | 3 CAD/BO modules | Legacy optimizers |
| `modules/parametric_CAD/two_point_method.py` | Legacy two-point method. | **Legacy Core** | `parametric_CAD_baseline` | Legacy optimizers |
| `modules/parametric_CAD/wing_diagnostic.py` | Legacy CAD diagnostic script. | **Legacy Utility** | 2 CAD modules | Legacy optimizers |
| `modules/parametric_CAD/test_*.py` (4 files) | Legacy standalone tests. | **Legacy Tests** | Internal siblings | Internal siblings |
| `modules/parametric_CAD/openfoam_runner/*` (4 files) | Older duplicate snapshot of `modules/openfoam_runner/`. | **Dead / Redundant Code** | Internal siblings | Internal siblings |
| `modules/parametric_CAD/bug_fix/*` (3 files) | Historical experimental branches and one-off patch scripts. | **Dead / Historical** | Internal siblings | Internal siblings |
| `modules/parametric_CAD/cl0/*` (3 files) | Historical $C_{L}=0$ branch files. | **Dead / Historical** | Internal siblings | Internal siblings |
| `modules/parametric_CAD/geometry_check/*` (3 files) | Historical constraint test branch files. | **Dead / Historical** | Internal siblings | Internal siblings |
| `modules/parametric_CAD/geometry_check_fix/*` (2 files)| Historical constraint test branch files. | **Dead / Historical** | Internal siblings | Internal siblings |
| `modules/openvsp_export/vsp_exporter.py` | Prototype exporter for OpenVSP CAD files via Python bindings. | **Experimental Utility** | *(None)* | *(None)* |
| `modules/xflr5_integration/xflr5_runner.py` | Unused standalone XFLR5 batch runner. | **Legacy Solver Adapter** | *(None)* | *(None)* |
| `modules/openfoam_runner/wing_optimization_main.py` | Predecessor optimization script inside openfoam_runner. | **Legacy Orchestration** | `CFD_machine_learning`, `openfoam_integration` | *(None)* |
| `modules/openfoam_runner/openfoam_integration.py` | Predecessor runner wrapper. | **Legacy Adapter** | `parametric_CAD_baseline` | Predecessor optimizer |
| `modules/openfoam_runner/test_integration.py` | Legacy OpenFOAM integration test. | **Legacy Test** | Internal siblings | *(None)* |
| `app/hooks/*` (2 PyInstaller hooks) | Build hooks for legacy desktop freezing. | **Build Utility** | *(None)* | *(None)* |

---

## 3. Explicit Architectural Flags

### (a) Circular Imports Flagged

> **Active Circular Dependency Detected:**  
> `modules/parametric_CAD/openfoam_integration.py` ⇄ `modules/parametric_CAD/wing_optimization_main.py`
>
> - **Line 313 & 335** in `modules/parametric_CAD/openfoam_integration.py`:  
>   `from wing_optimization_main import ParametricWing`
> - **Line 21** in `modules/parametric_CAD/wing_optimization_main.py`:  
>   `from openfoam_integration import OpenFOAMCFDEvaluator, run_openfoam_cfd`
>
> **Root Cause**: The solver adapter reached back into its caller orchestrator to obtain the wing data structure.  
> **Resolution in Target Structure**: When moving to `core/geometry/parametric_wing.py`, both modules will import the domain entity from `core/geometry/` rather than from each other.

---

### (b) UI Code Mixed with Core BO / CFD Logic

> **Severe UI / Core Logic Entanglement Found:**
>
> 1. **`app/app.py` (1,485 Lines - Streamlit)**:
>    - Imports 15 internal modules from every tier of the project.
>    - Embeds OpenFOAM meshing parameter generation, cluster SSH execution, file reading, and Bayesian optimization loops directly inside Streamlit button click handlers.
>    - State is held in global `st.session_state` dicts without headless decoupling, preventing automated CLI or programmatic execution.
>
> 2. **Tkinter GUI Code in Backend Modules**:
>    - `modules/fluent_auto/fluent_UI.py`, `fluent_UI_26.py`, `fluent_UI_v2.py`, `auto_graph.py`, and `modules/vs_auto/vs_auto_ui.py` import `tkinter` and construct desktop windows inside computational directories.
>
> 3. **Mathematical Core Hidden in UI Directory**:
>    - `app/analysis/richardson.py` is a pure mathematical implementation of Roache's GCI convergence calculation, yet it lives under `app/`. It has zero UI dependencies and belongs in `core/aerodynamics/`.

---

### (c) Over-Imported Modules (Fan-In $\ge$ 4)

Modules imported by 4 or more other modules represent critical architectural hubs. Some are genuine shared foundations, while others bundle too many responsibilities:

1. `modules/parametric_CAD/geometry_validation.py` *(Imported by 9 modules)*:
   - **Verdict**: **Genuine shared core domain logic**. Belongs in `core/geometry/validation.py`. Clean interface, no solver dependencies.
2. `modules/CFD_machine_learning.py` *(Imported by 9 modules)*:
   - **Verdict**: **Needs splitting**. Currently bundles: (i) Co-Kriging surrogate model, (ii) Multi-fidelity GPyTorch GP, (iii) Acquisition functions (`ei`, `lcb`, `pi`, `augmented_ei`), (iv) Exploration parameter scheduling ($\xi(t)$), and (v) Monolithic `WingOptimizer` loop. Should be decomposed into `core/bo/surrogate.py`, `core/bo/acquisition.py`, and `core/bo/optimizer.py`.
3. `modules/openfoam_runner/case_generator.py` *(Imported by 7 modules)*:
   - **Verdict**: **Needs separation of config schema from generator logic**. Currently imports `stl_geometry.py` and generates dictionaries, while also defining `MeshConfig` (imported by UI pages for parameter forms). `MeshConfig` should move to `config/mesh_config.py` so UI pages do not need to import dictionary template engines.
4. `modules/xflr5_integration/parametric_wing.py` *(Imported by 5 modules)*:
   - **Verdict**: **Genuine shared core entity**. Wing geometric representation used across AVL, OpenFOAM, and XFOIL. Belongs in `core/geometry/parametric_wing.py`.
5. `modules/openfoam_runner/runner.py` *(Imported by 5 modules)*:
   - **Verdict**: **Genuine solver adapter facade**. Coordinates case generation, cluster execution, and extraction.
6. `app/extraction/stall_detection.py` *(Imported by 5 modules)*:
   - **Verdict**: Legacy curve-smoothing utility. Should be merged with `stall_detector.py` into `core/aerodynamics/stall_detection.py`.
7. `modules/openfoam_runner/extractor.py` & `cluster_runner.py` *(Imported by 4 modules each)*:
   - **Verdict**: **Genuine adapters**. Clean separation of remote SSH/SLURM operations and post-processing table parsing.

---

### (d) God Modules (High Fan-Out & Excessive Responsibilities)

1. **`multi_fidelity_campaign.py`** *(1,729 LOC — Fan-Out: 9 internal modules)*:
   - Imports: `CFD_machine_learning`, `lf_evaluator`, `avl_runner`, `baseline_loader`, `case_generator`, `runner`, `geometry_validation`, `parametric_wing`, `stall_detector`.
   - **Why it is a God Module**:
     * Defines hardcoded machine paths (`AVL_PATH`, `XFOIL_CONFIG`, `DEFAULT_CLUSTER_CONFIG`) directly at module top.
     * Contains disk persistence schema and JSON serialization (`CampaignCheckpoint`).
     * Implements low-level evaluation dispatch and error handling (`MultiFidelityEvaluator`).
     * Implements the high-level outer optimization loop (`MultiFidelityCampaign.run()`).
     * Mixes diagnostic printing, timing, file system layout creation, and mathematical convergence evaluation in one file.

2. **`app/app.py`** *(1,485 LOC — Fan-Out: 15 internal modules)*:
   - The original Streamlit monolithic dashboard. It acts as both GUI layout and backend runner.
   - Now superseded by the modern NiceGUI application (`app/nicegui_app.py` + `app/pages/*`).

3. **`modules/parametric_CAD/wing_optimization_ULTIMATE.py`** *(1,180 LOC — Fan-Out: 7 internal modules)*:
   - Legacy optimization script attempting to do CAD generation, OpenFOAM calls, kriging fitting, diagnostic logging, and CSV polar generation.

---

## 4. Proposed Target Folder Structure

Based strictly on the **actual responsibilities** identified above (avoiding aspirational bloat), the target layout cleanly decouples:
1. Pure scientific/mathematical logic (**`core/`**)
2. Subprocess & solver wrappers (**`adapters/`**)
3. Data structures & config schemas (**`config/`**)
4. Modern web UI (**`app/`**)
5. Historical code preservation (**`legacy/`**)
6. Tests and diagnostic utilities (**`tests/`**, **`tools/`**)

### 4.1 Target Directory Layout

```
Code/
├── core/                               # PURE SCIENTIFIC LOGIC (No UI, no external subprocess I/O)
│   ├── __init__.py
│   ├── bo/                             # Surrogate modeling & Bayesian Optimization
│   │   ├── __init__.py
│   │   ├── surrogate.py                # Co-Kriging & GPyTorch GP models (from CFD_machine_learning.py)
│   │   ├── acquisition.py              # Acquisition functions (EI, LCB, PI) & xi schedules
│   │   └── optimizer.py                # High-level WingOptimizer class
│   ├── geometry/                       # Wing parametrization & constraint checks
│   │   ├── __init__.py
│   │   ├── parametric_wing.py          # ParametricWing & CSTAirfoil (from modules/xflr5_integration/)
│   │   ├── validation.py               # GeometryValidator constraints (from modules/parametric_CAD/)
│   │   └── stl_generator.py            # STL surface generator (from modules/openfoam_runner/)
│   ├── aerodynamics/                   # Aerodynamic mathematical routines
│   │   ├── __init__.py
│   │   ├── stall_detection.py          # Bisection & polar stall routines (stall_detector.py)
│   │   └── richardson_gci.py           # Roache GCI extrapolation (from app/analysis/richardson.py)
│   └── orchestration/                  # Multi-fidelity campaign execution
│       ├── __init__.py
│       ├── campaign.py                 # MultiFidelityCampaign outer loop (from multi_fidelity_campaign.py)
│       ├── evaluator.py                # MultiFidelityEvaluator dispatch interface
│       └── checkpoint.py               # CampaignCheckpoint JSON serialization
│
├── adapters/                           # EXTERNAL SOLVER INTERFACES & SUBPROCESS WRAPPERS
│   ├── __init__.py
│   ├── openfoam/                       # OpenFOAM CFD pipeline
│   │   ├── __init__.py
│   │   ├── runner.py                   # Local OpenFOAM execution controller
│   │   ├── case_generator.py           # blockMesh/snappyHexMesh case directory generator
│   │   ├── cluster_runner.py           # Remote SSH / SLURM HPC executor
│   │   └── extractor.py                # forceCoeffs log parser & convergence extractor
│   ├── avl/                            # Athena Vortex Lattice interface
│   │   ├── __init__.py
│   │   └── avl_runner.py               # AVL binary subprocess executor & polar parser
│   ├── xfoil/                          # XFOIL interface
│   │   ├── __init__.py
│   │   └── xfoil_runner.py             # Headless XFOIL subprocess wrapper
│   ├── low_fidelity.py                 # LowFidelityEvaluator (from lf_evaluator.py: AVL+XFOIL polar)
│   └── synthetic.py                    # SyntheticSolverAdapter (from synthetic_benchmark.py)
│
├── config/                             # CONFIGURATION SCHEMAS & DEFAULTS
│   ├── __init__.py
│   ├── baseline_config.py              # BaselineConfig schema (from modules/baseline_loader.py)
│   ├── mesh_config.py                  # MeshConfig dataclass (extracted from case_generator.py)
│   └── paths.py                        # External binary paths & default cluster configurations
│
├── app/                                # NICEGUI FRONTEND (Web Interface)
│   ├── __init__.py
│   ├── run_app.py                      # Application launcher
│   ├── nicegui_app.py                  # App shell, dark theme, navigation bar, and router
│   ├── pages/                          # Routed pages
│   │   ├── __init__.py
│   │   ├── mf_optim.py                 # Multi-Fidelity BO dashboard
│   │   ├── aoa_sweep.py                # Angle-of-Attack CFD sweep page
│   │   └── gci_wizard.py               # Roache GCI mesh convergence wizard
│   ├── components/                     # Reusable UI widgets
│   │   ├── __init__.py
│   │   └── file_browser.py             # File system browser widget
│   └── visualization/                  # Plotting utilities
│       ├── __init__.py
│       └── plotter.py                  # Plotly/Matplotlib visualizers
│
├── legacy/                             # ARCHIVED / DEPRECATED HISTORIC CODE
│   ├── streamlit_app/                  # Old Streamlit monolith (app.py, app_code.py, gui_utils.py)
│   ├── fluent_automation/              # Old Ansys Fluent scripts (modules/fluent_auto/*, app/automation/*)
│   ├── parametric_cad_v1/              # Pre-multi-fidelity monolithic optimizers & CAD experiments
│   └── vs_auto/                        # Visual Studio automation scripts
│
├── tests/                              # TEST SUITE
│   ├── unit/                           # Fast unit tests (surrogate, geometry, stall, GCI)
│   └── integration/                    # Pipeline tests (synthetic benchmark, OpenFOAM integration)
│
└── tools/                              # ENVIRONMENT & DIAGNOSTIC TOOLS
```

---

## 5. Migration Strategy & Recommendations

1. **Phase 1: Zero-Risk Re-export Packaging**
   - Create the target folder structure (`core/`, `adapters/`, `config/`, `legacy/`).
   - Move modules into their respective packages.
   - Retain backward-compatible shims in `modules/` and root (e.g., `multi_fidelity_campaign.py` simply imports from `core.orchestration.campaign`) so existing scripts and tests do not break immediately.

2. **Phase 2: Eliminate `sys.path` Hacks**
   - Convert the project into a proper editable package (`pip install -e .` with `pyproject.toml`).
   - Replace relative/ad-hoc imports with clean absolute imports (`from core.bo.surrogate import WingOptimizer`, `from adapters.openfoam import OpenFOAMRunner`).

3. **Phase 3: Decompose `multi_fidelity_campaign.py`**
   - Extract `CampaignCheckpoint` into `core/orchestration/checkpoint.py`.
   - Extract `MultiFidelityEvaluator` into `core/orchestration/evaluator.py`.
   - Extract `AVL_PATH`, `XFOIL_CONFIG`, and `DEFAULT_CLUSTER_CONFIG` into `config/paths.py`.

4. **Phase 4: Decompose `modules/CFD_machine_learning.py`**
   - Separate Co-Kriging and GPyTorch GP models (`core/bo/surrogate.py`) from acquisition functions and $\xi$ schedules (`core/bo/acquisition.py`).
