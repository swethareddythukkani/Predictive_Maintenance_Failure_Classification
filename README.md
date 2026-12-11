# Predictive_Maintenance_Failure_Classification
**Live Demo:** <http://localhost:8501/> enter machine readings, get the failure probability, the recommendation at both thresholds, and a per-prediction SHAP explanation.

An end-to-end machine learning project implemented in Jupyter Notebook and served via Streamlit on the AI4I 2020 industrial predictive-maintenance benchmark. Rather than stopping at raw classification accuracy, it solves the operational question that actually drives maintenance policy: at what failure-probability threshold does inspecting a machine save money when a missed failure and a false alarm have very different costs?

Stack: Python, Jupyter Notebook, pandas, scikit-learn, XGBoost, SHAP, Matplotlib, Streamlit.
