# AeroTwin – Research Objectives

## 1. Primary Objective

To design and develop a hybrid Physics-Informed Neural Network (PINN) framework integrated with Computational Fluid Dynamics (CFD) data for predicting aerodynamic flow characteristics around aircraft wings, with an eventual extension towards a three-dimensional aerodynamic digital twin.

## 2. Specific Objectives

### Objective 1: Understand the Aerodynamic System
- Study aircraft wing geometry and aerodynamic principles.
- Understand the NACA 0012 airfoil profile.
- Study airflow behaviour under selected operating conditions.
- Identify the relevant physical variables and boundary conditions.

### Objective 2: Study Governing Fluid Dynamics Equations
- Understand the continuity equation.
- Study the Navier–Stokes momentum equations.
- Understand the role of fluid density, viscosity, velocity and pressure.
- Formulate the physics constraints required for PINN training.

### Objective 3: CFD Data Collection and Analysis
- Identify suitable CFD datasets or simulation tools.
- Obtain reference flow-field data for the selected airfoil geometry.
- Analyse velocity, pressure and spatial coordinates.
- Perform data cleaning, preprocessing and exploratory data analysis.
- Prepare training, validation and testing datasets.

### Objective 4: Develop the PINN Architecture
- Design a neural network that accepts spatial coordinates and selected airflow conditions.
- Predict velocity components and pressure.
- Implement automatic differentiation to calculate required physical derivatives.
- Develop data-based and physics-based loss functions.
- Investigate suitable optimizers and training strategies.

### Objective 5: Integrate CFD Data with PINN
- Train the PINN using available CFD reference data.
- Incorporate governing equation residuals into the training process.
- Apply suitable initial and boundary conditions.
- Evaluate the contribution of CFD data and physics constraints to model performance.

### Objective 6: Model Evaluation and Validation
- Compare PINN predictions with reference CFD results.
- Evaluate prediction errors using suitable metrics such as MAE, RMSE and relative error.
- Analyse velocity and pressure distributions.
- Examine whether predictions satisfy the governing physical constraints.
- Measure inference time and compare it with the reference CFD workflow.

### Objective 7: Three-Dimensional Extension and Visualization
- Extend the validated methodology from a 2D airfoil to a finite-span 3D wing.
- Investigate prediction of three-dimensional velocity components.
- Visualize pressure and velocity distributions using 3D visualization tools.
- Develop a prototype digital twin interface for exploring model predictions.

## 3. Research Questions

1. Can a PINN learn aerodynamic flow fields using both CFD data and governing physical equations?
2. How accurately can the model predict velocity and pressure distributions around an airfoil?
3. Does incorporating physics constraints improve physical consistency compared with a purely data-driven neural network?
4. How does model performance change under different selected airflow conditions?
5. Can the validated approach be extended from a 2D airfoil to a finite-span 3D wing?
6. Can the trained model provide faster predictions than running new CFD simulations for comparable conditions?

## 4. Expected Research Contributions

- A hybrid CFD-data and physics-informed learning workflow for aerodynamic prediction.
- A PINN architecture for estimating airflow velocity and pressure fields.
- A comparative evaluation of data-driven and physics-informed predictions.
- An investigation of extending airfoil-based PINN modelling towards finite-span 3D wing geometries.
- A 3D visualization prototype for exploring aerodynamic predictions.

These contributions are intended research goals. Their novelty and effectiveness will be established through literature review and experimental validation.
