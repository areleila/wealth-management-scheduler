# Wealth Management | Online Scheduling

A portfolio prototype for a digital advisor appointment journey. Clients can select a meeting topic, advisor, channel and available time, while an operations dashboard surfaces booking volume and estimated no-show risk.

## Product problem

Manual scheduling can create friction and unused advisor capacity. The proposed workflow makes available appointments visible and explores whether targeted reminders could reduce missed appointments.

## Features

- Self-service booking with available slots and weekday scheduling
- SQLite persistence and a unique active-slot constraint to prevent double-booking
- Cancellation and live operational reporting
- Logistic regression trained on 2,500 reproducible synthetic historical appointments
- Holdout evaluation and feature coefficient chart

## Architecture

`Streamlit UI → Python booking service → SQLite`

`Synthetic history → train/test split → scikit-learn pipeline → illustrative no-show score`

## Run locally

Requires Python 3.10+.

```bash
pip install streamlit pandas numpy scikit-learn
streamlit run app.py
```

Book a future weekday appointment using a fictional reference. Open the Operations dashboard to see and cancel bookings; open Model evaluation to inspect metrics. The database is created locally on first run.

## Analytics and validation

| Metric | Observed on synthetic holdout |
|---|---:|
| Holdout records | 625 |
| ROC-AUC | 0.678 |
| Brier score (lower is better) | 0.158 |

The train/test split is stratified and preprocessing is fit on training data only. The simulation contains known associations with lead time, prior missed appointments, meeting channel and afternoon slots. Results may vary by library version.

Core smoke tests passed for booking creation, duplicate-slot rejection, cancellation, slot reopening and model training. The Streamlit interface itself has not been end-to-end tested.

## Next steps and limitations

Measure conversion and advisor utilization with an instrumented funnel; test reminders in a randomized experiment; validate the model against time-separated real-world data and check fairness before deployment. This is an AI-assisted demonstration using generated data, not a deployed bank system. It is not suitable for real client data or service eligibility decisions.
