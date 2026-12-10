# AeroTwin – Project Scope

## 1. Project Overview

**Project Name:** AeroTwin

**Project Domain:** Artificial Intelligence, Machine Learning, Computational Fluid Dynamics and Aerospace Engineering

**Research Area:** Physics-Informed Neural Networks for Aerodynamic Flow Prediction

**Project Type:** Hybrid CFD and PINN-based aerodynamic digital twin prototype

## 2. Scope of Work

The project focuses on developing a prototype framework that combines CFD simulation data with physics-informed deep learning to predict airflow characteristics around aircraft wings.

The implementation will be completed progressively, beginning with a two-dimensional airfoil and extending towards a three-dimensional finite-span wing.

## 3. Initial Physical Configuration

| Parameter | Initial selection |
|---|---|
| Geometry | NACA 0012 airfoil |
| Initial geometry dimension | 2D |
| Extension geometry | Finite-span 3D wing |
| Flow assumption | Low-speed, incompressible |
| Initial flow condition | Steady-state |
| Modelling approach | Hybrid CFD + PINN |
| Primary outputs | Velocity and pressure |
| Computing approach | GPU-accelerated where available |

The physical configuration and boundary conditions must be finalized before simulation. The initial steady, incompressible assumption is a project simplification, not a claim that all aircraft aerodynamic flows behave this way.

## 4. Input and Output Variables

### Inputs

- Spatial coordinates: x, y for the initial 2D model.
- Three-dimensional coordinates: x, y, z for the extended model.
- Selected airflow conditions.
- Angle of attack, when included in the parameterized model.
- Reference CFD data for training and validation.

### Outputs

For the initial 2D model:
- Horizontal velocity (u).
- Vertical velocity (v).
- Pressure (p).

For the extended 3D model:
- Horizontal velocity (u).
- Vertical velocity (v).
- Spanwise velocity (w).
- Pressure (p).

## 5. Governing Physics

The initial model will investigate the incompressible Navier–Stokes equations.

### Continuity Equation

For incompressible flow:

∂u/∂x + ∂v/∂y = 0

### Momentum Equations

The two-dimensional momentum equations will be formulated for the selected steady-flow assumptions, including pressure gradients and viscous effects.

The three-dimensional extension will include the additional spanwise velocity component and corresponding spatial derivatives.

The final equations, nondimensionalization, Reynolds number and boundary conditions will be documented before implementation.

## 6. Proposed System Architecture

The proposed workflow consists of:

1. **Geometry preparation:** Create the NACA 0012 airfoil and later the finite-span wing.
2. **CFD simulation:** Generate reference aerodynamic flow-field data.
3. **Data preprocessing:** Clean, normalize and organize simulation data.
4. **PINN development:** Build the neural network using PyTorch.
5. **Physics integration:** Calculate governing equation residuals using automatic differentiation.
6. **Model training:** Combine data loss and physics loss.
7. **Validation:** Compare predictions with CFD reference results.
8. **Visualization:** Display pressure and velocity distributions.
9. **Digital twin prototype:** Provide an interface to explore predictions under supported operating conditions.

## 7. Proposed Technology Stack

| Component | Proposed technology |
|---|---|
| Programming language | Python 3.11 |
| Deep learning | PyTorch |
| PINN implementation | Custom PyTorch model |
| CFD simulation | OpenFOAM |
| Geometry and meshing | Gmsh |
| Data processing | NumPy, Pandas |
| Visualization | PyVista, Plotly |
| Experiment tracking | MLflow |
| Version control | Git and GitHub |
| Computing | CUDA-compatible GPU, when available |

Tools may be adjusted depending on dataset availability, hardware and mentor approval.

## 8. Project Phases

### Phase 1: Research and Problem Formulation
- Define the research problem.
- Review PINN and aerodynamic modelling literature.
- Study governing equations.
- Finalize physical assumptions and boundary conditions.

### Phase 2: CFD Data Preparation
- Select the airfoil geometry.
- Generate or obtain CFD data.
- Perform preprocessing and exploratory data analysis.
- Prepare model input and output variables.

### Phase 3: PINN Development
- Design the neural network.
- Implement data and physics loss functions.
- Train and tune the model.
- Record training and validation performance.

### Phase 4: Validation and 3D Extension
- Compare predictions with CFD results.
- Analyse physical consistency.
- Investigate extension to finite-span 3D wing geometry.
- Evaluate computational performance.

### Phase 5: Digital Twin Visualization
- Develop interactive visualization.
- Display velocity and pressure fields.
- Present supported operating conditions.
- Prepare final demonstration and documentation.

## 9. Deliverables

- Research problem statement.
- Research objectives and project scope.
- Literature review.
- Governing equations and boundary conditions.
- CFD dataset or simulation results.
- Data preprocessing and EDA notebooks.
- PINN architecture and training code.
- Model evaluation results.
- 2D and, if achieved, 3D flow visualizations.
- Project report and presentation.
- Final prototype demonstration.

## 10. Out of Scope for the Initial Prototype

The following are not guaranteed deliverables for the initial implementation:

- Complete aircraft-body aerodynamic simulation.
- Full aircraft flight-dynamics simulation.
- High-fidelity turbulent flow prediction across all Reynolds numbers.
- Compressible, transonic or hypersonic flow modelling.
- Real-time wind-tunnel or aircraft sensor integration.
- Production-ready aircraft design certification.

These may be considered future extensions after the baseline model is validated.

## 11. Assumptions and Dependencies

- Suitable CFD data or computational resources must be available.
- The selected geometry and physical assumptions must be approved by the project mentor.
- Boundary conditions and operating parameters must be clearly defined.
- GPU availability may influence training time and model complexity.
- The 3D extension depends on successful validation of the initial 2D model.

## 12. Success Criteria

The project will be considered successful when:

1. A reproducible CFD-data preparation workflow is established.
2. A PINN model is trained using data and physics-based constraints.
3. Predictions are quantitatively compared against reference CFD results.
4. Physical consistency is evaluated using governing equation residuals.
5. The initial aerodynamic flow predictions are visualized.
6. A documented attempt or validated implementation of the 3D extension is presented.

The final evaluation will report measured accuracy, limitations and computational performance rather than assuming that PINNs always outperform CFD.
