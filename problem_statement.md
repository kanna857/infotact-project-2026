# AeroTwin – Problem Statement

## Project Title
**AeroTwin: A Hybrid Physics-Informed Neural Network Framework for Three-Dimensional Aircraft Aerodynamics Prediction and Digital Twin Simulation**

## 1. Background

Aircraft aerodynamic performance depends on the interaction between an aircraft's geometry and the surrounding airflow. Understanding airflow velocity, pressure distribution and flow behaviour around aircraft wings is essential for aerodynamic analysis and design.

Computational Fluid Dynamics (CFD) is widely used to simulate these flow characteristics. However, conducting repeated CFD simulations under different operating conditions can require considerable computational resources and processing time.

Physics-Informed Neural Networks (PINNs) provide an alternative approach by combining neural networks with governing physical equations. By incorporating fluid mechanics principles into the learning process, PINNs can learn flow-field predictions while respecting physical constraints.

## 2. Problem Definition

This project aims to develop a hybrid CFD and Physics-Informed Neural Network framework for predicting airflow characteristics around an aircraft wing.

The proposed system will initially investigate airflow around a two-dimensional NACA 0012 airfoil and subsequently extend the methodology to a finite-span three-dimensional wing.

The framework will use CFD-generated simulation data alongside governing fluid dynamics equations to train a PINN model. The trained model will estimate airflow velocity components and pressure distribution at different spatial locations and selected aerodynamic operating conditions.

The predicted results will be evaluated against reference CFD results to assess accuracy, physical consistency and computational performance.

## 3. Key Challenges

- Repeated CFD simulations can be computationally expensive.
- Neural networks trained only on data may produce physically inconsistent predictions.
- PINNs can experience training difficulties when solving complex fluid dynamics equations.
- Extending two-dimensional flow prediction to three-dimensional wing geometries introduces additional computational and modelling challenges.
- Predictions must be validated against reliable numerical reference solutions.

## 4. Proposed Solution

A hybrid CFD-PINN framework will be developed with the following approach:

1. Define an aircraft wing geometry based on the NACA 0012 airfoil.
2. Establish suitable airflow conditions and governing equations.
3. Generate or obtain reference CFD simulation data.
4. Preprocess the CFD data and identify relevant flow variables.
5. Develop a neural network incorporating fluid dynamics constraints.
6. Train the model using CFD data and physics-based loss functions.
7. Evaluate predicted velocity and pressure fields against CFD reference results.
8. Extend the validated approach towards a finite-span 3D wing.
9. Visualize aerodynamic flow fields through interactive 3D visualization.

## 5. Expected Outcome

The expected outcome is a prototype aerodynamic digital twin capable of estimating airflow velocity and pressure distributions around a wing under selected operating conditions.

The framework will demonstrate how CFD simulation data and physics-informed learning can be integrated for aerodynamic flow prediction.

**Important:** The project will evaluate whether the trained model can provide useful predictions with lower inference cost than running a new CFD simulation. This improvement will be measured rather than assumed.
