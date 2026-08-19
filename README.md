\# 🧪 Chemical Reactor Yield Prediction



\## Physics-Informed Machine Learning Surrogate for Continuous Flow Reactor Optimization



A machine learning framework for predicting the overall yield of desired product \*\*B\*\* in a non-isothermal continuous flow reactor.



The project combines \*\*machine learning, chemical engineering intuition, feature engineering, hyperparameter optimization, and explainable AI\*\* to build a fast surrogate model capable of predicting reactor performance without repeatedly solving computationally expensive reactor simulations.



\---



\## 🚀 Problem Statement



Modern chemical reactors involve complex nonlinear interactions between:



\- Reactant concentration

\- Flow rate

\- Reactor geometry

\- Feed temperature

\- Jacket temperature

\- Reaction kinetics

\- Heat transfer

\- Residence time



Traditional physics-based simulations can be computationally expensive when reactor operating conditions need to be evaluated repeatedly.



The objective of this project is to develop a \*\*data-driven surrogate model\*\* that can rapidly predict reactor performance from operating conditions.



\---



\## ⚗️ Chemical Process



The reactor follows a series-parallel reaction network:



```text

A ──────> B ──────> C

&#x20;      k1        k2

