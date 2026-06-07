# ⚡ Multi-Agent EV Charging Optimization and Forecasting System

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Gradient%20Boosting%20%7C%20RL-orange)
![Data Science](https://img.shields.io/badge/Data%20Science-Pandas%20%7C%20NumPy-lightgrey)

## 📖 Project Overview
This project is an end-to-end machine learning framework designed to optimize Electric Vehicle (EV) charging infrastructure. It bridges **macro-level smart grid congestion** (city-wide spatial tracking) with **micro-level human behavioral economics** (individual driver price elasticity). 

The system utilizes a multi-agent architecture to forecast energy demand, simulate dynamic Time-of-Use (TOU) pricing, and ultimately deploy a reinforcement learning loop to balance grid loads while maximizing station revenue.

---

## 📊 Datasets
We operate on two parallel data streams to capture both the macro and micro environments:
* **Macro Stream (UrbanEV Dataset - Shenzhen):** City-wide spatial-temporal grid data across 248 charging nodes. Contains time-series matrices for volume, occupancy, and duration, alongside static station capacity and spatial adjacency graphs.
* **Micro Stream (ACN Dataset - California):** Transaction-level charging session logs containing exact individual driver behavior, connection boundaries, delivered energy (`kWh`), and session durations.

---

## 🏗️ System Architecture & Pipeline

### Stage 1: Spatio-Temporal Data Ingestion 
* Melted wide UrbanEV matrices into a longitudinal `(T x N)` tabular format.
* Extracted temporal flags (`hour`, `day_of_week`, `is_weekend`, `month`).
* Calculated moving utilization rates and queue proxies based on node capacity and spatial adjacency.

### Stage 2: Macro-System Forecasting (Demand Prediction Agent)
* **Objective:** Predict `demand_volume_kWh` for the next hour at any given node.
* **Methodology:** Deployed a Gradient Boosting framework.
* **Engineering Highlight (Data Leakage Prevention):** Avoided time-series data leakage by implementing strict chronological time-splitting (80/20) and restricting the model to 24-hour horizon-safe features (e.g., `demand_lag_24`). 
* **Performance:** Achieved a realistic $R^2$ score of **~0.93**.

### Stage 3: Micro-Behavioral & Economic Simulation (Pricing Agent)
* **Objective:** Overlay dynamic Time-of-Use (TOU) tariffs onto the ACN session logs to simulate human reaction to surge pricing.
* **Economic Parameters:** Modeled driver response using an elasticity coefficient of `-0.4` against a base tariff of `$0.25/kWh`.
* **Engineering Highlight (The TOU Trap):** Proved mathematically that static pricing rules (e.g., blanket off-peak discounts) result in net revenue losses (e.g., -2.17%) despite shifting physical load, justifying the need for algorithmic optimization.

### Stage 4: Monitoring & Learning Closed-Loop Agent *(Current Phase)*
* **Objective:** Build a Reinforcement Learning (RL) agent or Contextual Bandit to dynamically tune tariff multipliers.
* **Reward Function:** Balances grid constraints and profit maximization:
  `Reward = (α × Revenue Gain %) - (β × Congestion Penalty)`

---

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, Gradient Boosting (GBM/Random Forest), TensorFlow/Keras
* **Data Visualization:** Matplotlib, Seaborn
* **Environment:** Jupyter Notebooks

---

## 📂 Project Structure
```text
├── data/
│   ├── raw/
│   │   ├── UrbanEV/            # Shenzhen macro datasets
│   │   └── ACN/                # California micro session logs
│   └── processed/
│       └── master_features.csv # Flattened and engineered pipeline data
├── notebooks/
│   ├── 01_Data_Ingestion_and_Preprocessing.ipynb
│   ├── 02_Demand_Prediction_Agent.ipynb
│   ├── 03_Micro_Behavioral_Simulation.ipynb
│   └── 04_Reinforcement_Learning_Optimizer.ipynb
├── src/                        # Core Python scripts and model classes
├── requirements.txt
└── README.md