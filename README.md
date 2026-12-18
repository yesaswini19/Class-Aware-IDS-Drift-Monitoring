"# Class-Aware-IDS-Drift-Monitoring" 
# Class-Aware IDS Drift Monitoring

### Selective Class-Level Reliability Verification for Adaptive Network Intrusion Detection

## 1. Project Overview

This project explores how a Network Intrusion Detection System (IDS) can distinguish between harmless changes in network behaviour and changes that actually reduce its ability to detect attacks.

An IDS should not automatically retrain whenever incoming network traffic changes. Instead, it should verify whether its detection performance has degraded, particularly for rare attack classes, before deciding to retrain.

The project uses an offline Python simulation with synthetic network-like data to compare different monitoring and retraining strategies.

## 2. Research Question

**Can an intrusion detection system distinguish between harmless changes in network behaviour and changes that actually degrade its detection capability, before deciding to retrain?**

## 3. Problem Statement

Network traffic patterns can change over time. These changes are not always harmful to an IDS.

- **Harmless Drift:** Network traffic distribution changes, but the IDS can still detect attacks effectively.
- **Harmful Drift:** Changes in attack patterns reduce the IDS's ability to identify malicious traffic.

A major challenge is that overall accuracy may hide poor detection of rare attack classes.

This project focuses on rare-class recall to evaluate whether an IDS continues to detect less frequent attacks.

## 4. Objectives

- Simulate harmless and harmful changes in network traffic.
- Study the effect of concept drift on IDS performance.
- Compare different drift monitoring and retraining strategies.
- Explore class-aware auditing under a limited label budget.
- Evaluate rare-class recall across repeated experiments.
- Compare statistical results using confidence intervals and a paired t-test.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Scikit-learn | Random Forest classifier |
| NumPy | Synthetic data generation |
| Pandas | Data processing and analysis |
| Matplotlib | Research graphs |
| SciPy | Statistical testing |
| VS Code | Development environment |

## 6. Simulation Design

The experiment generates synthetic network-like records rather than using a real network traffic dataset.

| Parameter | Value |
|---|---:|
| Total records per run | 60,000 |
| Batch size | 200 |
| Number of batches | 300 |
| Features per record | 10 |
| Number of classes | 3 |
| Random Forest trees | 100 |
| Label budget | 5% |
| Labels per run | 3,000 |
| Random seeds | 10 per strategy |

### Class Distribution

Initial class distribution:

- Class 0: Normal traffic (90%)
- Class 1: Attack type 1 (7%)
- Class 2: Rare attack type 2 (3%)

### Drift Scenarios

**Harmless Drift (15,000–30,000 records)**

- Class proportions change from 90/7/3 to 80/14/6.
- Nuisance features are shifted.
- The observed traffic distribution changes.

**Harmful Drift (starts at 30,000 records and becomes fully applied by 39,000)**

- The feature pattern of the rare attack class gradually changes.
- The existing model may fail to recognize the changed attack pattern.

## 7. Strategies Compared

Four strategies are evaluated:

### 1. Never Retrain
The initial model is retained throughout the simulation without updates.

### 2. KS-Based Retraining
Uses the Kolmogorov–Smirnov (KS) test to identify changes in feature distributions and trigger retraining.

### 3. Random Audit
Selects a limited number of records randomly, obtains their true labels, and uses the audited results to estimate rare-class performance.

### 4. Class-Aware Audit
Gives additional attention to suspicious records that are predicted as non-rare classes but have more than 5% predicted probability of belonging to the rare class.

The purpose is to improve verification of rare-class reliability under a limited label budget.

## 8. Experimental Results

The corrected experiment was conducted using 10 matched random seeds for each strategy, resulting in 40 runs.

| Strategy | Average Rare-Class Recall | Std. Deviation | Average Retrains |
|---|---:|---:|---:|
| Class-Aware Audit | **88.07%** | 4.37% | 1.10 |
| Random Audit | 73.03% | 8.61% | 1.30 |
| KS Retrain | 10.90% | 23.49% | 3.10 |
| Never Retrain | 10.56% | 12.45% | 0.00 |

All strategies used the same label budget of 3,000 labels per run.

### Key Findings

- Class-aware auditing achieved the highest average rare-class recall.
- It improved average rare-class recall by 15.04 percentage points compared with random auditing.
- It had a lower average number of retraining events than random auditing.
- KS-based retraining reacted to harmless distribution changes in the reported runs.
- Detecting distribution changes does not necessarily mean detecting performance degradation.

## 9. Statistical Analysis

The corrected experiment includes:

- Mean and standard deviation across simulation seeds.
- 95% t-based confidence intervals.
- Paired t-test comparing class-aware auditing with random auditing.

### Paired T-Test Results

| Measurement | Result |
|---|---:|
| Matched seeds | 10 |
| Mean paired improvement | 15.04 percentage points |
| T-statistic | 5.1924 |
| P-value | 0.0006 |

The p-value is below the 0.05 significance threshold, indicating a statistically significant difference in the paired simulation results.

These findings apply to the current synthetic experimental setup and do not establish real-world effectiveness.

## 10. Project Structure

Main files used in the experiment:

```text
Class-Aware-IDS-Drift-Monitoring/
│
├── sim_corrected.py
├── paired_test_corrected.py
├── graphs.py
├── statistics.py
├── confidence_intervals.py
│
├── simulation_results.csv
├── statistical_summary_corrected.csv
├── confidence_intervals_corrected.csv
│
├── README.md
└── [Generated research graphs]
```

## 11. How to Run

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Class-Aware-IDS-Drift-Monitoring.git
```

### Step 2: Open the Project Folder

```bash
cd Class-Aware-IDS-Drift-Monitoring
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install numpy pandas scikit-learn matplotlib scipy
```

### Step 5: Run the Simulation

```bash
python sim_corrected.py
```

### Step 6: Run the Paired Statistical Test

```bash
python paired_test_corrected.py
```

### Step 7: Generate Research Graphs and Statistics

```bash
python graphs.py
python statistics.py
python confidence_intervals.py
```

The analysis scripts use the generated `simulation_results.csv`. Run the simulation first if you need to regenerate the results.

## 12. Scope and Limitations

- This project is an offline Python simulation.
- Synthetic data is used instead of real network traffic.
- The experiment does not involve live network monitoring or real attack execution.
- Results are specific to the implemented simulation settings.
- Further testing on real network traffic and additional drift scenarios would be required before making real-world performance claims.

## 13. Conclusion

This project investigates selective class-level reliability verification for adaptive Network Intrusion Detection Systems.

The corrected simulation results indicate that class-aware auditing achieved better rare-class recall than random auditing under the same label budget.

The experiment also demonstrates why distribution changes and actual detection-performance degradation should be considered separately when deciding whether an IDS should retrain.

**The results provide preliminary evidence from synthetic simulation and form a basis for further research into reliable and adaptive intrusion detection.**

---

**Project Type:** Cybersecurity Research / Machine Learning Simulation  
**Language:** Python  
**Focus Areas:** Intrusion Detection Systems, Concept Drift, Class-Aware Auditing, Rare-Class Detection, Adaptive Machine Learning
