Corrected IDS simulation analysis scripts

1. Copy graphs.py, statistics.py, and confidence_intervals.py into the same
   folder as your corrected simulation_results.csv.
2. Activate your virtual environment.
3. Install dependencies if needed:
       pip install pandas matplotlib scipy
4. Run:
       python graphs.py
       python statistics.py
       python confidence_intervals.py

Outputs:
- Five PNG graphs
- statistical_summary_corrected.csv
- confidence_intervals_corrected.csv

Important:
- These scripts read the latest simulation_results.csv in the current folder.
- Close old graph image viewers if you want to distinguish newly generated files.
- A missing first_alarm (None) becomes NaN. Its detection delay is undefined,
  so it is omitted from the average detection-delay calculation.
- The t-based confidence intervals describe variation across the 10 simulation
  seeds; they do not establish real-world performance.
