"""Wealth management advisor scheduling — synthetic-data portfolio prototype."""
from datetime import date, datetime, timedelta
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ADVISORS = ["Advisor A", "Advisor B", "Advisor C"]
SLOTS = ["09:00", "10:00", "11:00", "13:00", "14:00", "15:00", "16:00"]
TOPICS = ["Financial planning", "Portfolio review", "Retirement planning"]
FEATURES = ["lead_days", "prior_no_shows", "virtual", "afternoon"]
DB = Path(__file__).with_name("appointments.db")


def generate_history(n=2500, seed=42):
    """Generate illustrative data; no real client records."""
    rng = np.random.default_rng(seed)
    lead = rng.integers(1, 31, n)
    prior = rng.poisson(0.5, n)
    virtual = rng.binomial(1, 0.6, n)
    afternoon = rng.binomial(1, 0.5, n)
    logit = -2.6 + 0.065 * lead + 0.65 * prior - 0.4 * virtual + 0.25 * afternoon
    p = 1 / (1 + np.exp(-logit))
    return pd.DataFrame({
        "lead_days": lead, "prior_no_shows": prior, "virtual": virtual,
        "afternoon": afternoon, "no_show": rng.binomial(1, p),
        "advisor": rng.choice(ADVISORS, n)
    })


def train_model(history):
    x_train, x_test, y_train, y_test = train_test_split(
        history[FEATURES], history["no_show"], test_size=0.25,
        random_state=42, stratify=history["no_show"]
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    return model, {
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "Brier score": brier_score_loss(y_test, probabilities),
        "Holdout size": len(y_test)
    }


def connect(path=DB):
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS bookings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reference TEXT NOT NULL,
            advisor TEXT NOT NULL,
            day TEXT NOT NULL,
            slot TEXT NOT NULL,
            topic TEXT NOT NULL,
            channel TEXT NOT NULL,
            risk REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'Booked'
        )
    """)
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS one_active_booking
        ON bookings(advisor, day, slot) WHERE status = 'Booked'
    """)
    conn.commit()
    return conn


def book(conn, reference, advisor, day, slot, topic, channel, risk):
    if advisor not in ADVISORS or slot not in SLOTS or topic not in TOPICS:
        raise ValueError("Invalid appointment selection.")
    if day < date.today() or datetime.combine(day, datetime.strptime(slot, "%H:%M").time()) <= datetime.now():
        raise ValueError("Select a future appointment.")
    if day.weekday() >= 5:
        raise ValueError("Weekend appointments are unavailable.")
    if not reference.strip() or channel not in ["Virtual", "In person"] or not 0 <= risk <= 1:
        raise ValueError("Invalid reference, channel or risk.")
    with conn:
        conn.execute(
            "INSERT INTO bookings (reference, advisor, day, slot, topic, channel, risk) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (reference.strip(), advisor, day.isoformat(), slot, topic, channel, float(risk))
        )


def cancel(conn, booking_id):
    with conn:
        return conn.execute(
            "UPDATE bookings SET status='Cancelled' WHERE id=? AND status='Booked'",
            (booking_id,)
        ).rowcount == 1


def available_slots(conn, advisor, day):
    if day < date.today() or day.weekday() >= 5:
        return []
    taken = {row[0] for row in conn.execute(
        "SELECT slot FROM bookings WHERE advisor=? AND day=? AND status='Booked'",
        (advisor, day.isoformat())
    )}
    return [slot for slot in SLOTS if slot not in taken and
            datetime.combine(day, datetime.strptime(slot, "%H:%M").time()) > datetime.now()]


def main():
    import streamlit as st
    st.set_page_config(page_title="Advisor Scheduling", page_icon="📅", layout="wide")
    st.title("Wealth management | Advisor scheduling")
    st.caption("Demonstration only · Simulated clients and outcomes · No financial recommendations")

    @st.cache_resource
    def fit():
        history = generate_history()
        model, metrics = train_model(history)
        return history, model, metrics

    history, model, metrics = fit()
    conn = connect()
    try:
        booking_tab, operations_tab, model_tab = st.tabs(["Book appointment", "Operations dashboard", "Model evaluation"])
        with booking_tab:
            st.subheader("Choose an appointment")
            left, right = st.columns(2)
            advisor = left.selectbox("Advisor", ADVISORS)
            day = right.date_input("Date", date.today() + timedelta(days=1), min_value=date.today(),
                                   max_value=date.today() + timedelta(days=90))
            free = available_slots(conn, advisor, day)
            if not free:
                st.warning("No available slots for this date. Choose a different weekday.")
            else:
                with st.form("booking"):
                    slot = st.selectbox("Available time", free)
                    reference = st.text_input("Fictional client reference", value="DEMO-001",
                                              help="Use a fictional code, not a real name or account number.")
                    topic = st.selectbox("Meeting topic", TOPICS)
                    channel = st.radio("Meeting channel", ["Virtual", "In person"], horizontal=True)
                    prior = st.number_input("Prior missed appointments (simulated)", min_value=0, max_value=10, value=0)
                    submitted = st.form_submit_button("Confirm appointment", type="primary")
                if submitted:
                    features = pd.DataFrame([{
                        "lead_days": (day - date.today()).days, "prior_no_shows": prior,
                        "virtual": int(channel == "Virtual"), "afternoon": int(slot >= "13:00")
                    }])[FEATURES]
                    risk = model.predict_proba(features)[0, 1]
                    try:
                        book(conn, reference, advisor, day, slot, topic, channel, risk)
                        st.success(f"Booked {advisor} on {day:%b %d} at {slot}.")
                        st.caption(f"Illustrative no-show probability: {risk:.0%}. Use for reminder planning only.")
                    except (sqlite3.IntegrityError, ValueError):
                        st.error("Booking unavailable or invalid. Refresh and try another slot.")
        with operations_tab:
            df = pd.read_sql_query("SELECT * FROM bookings ORDER BY day, slot", conn)
            active = df[df.status == "Booked"]
            upcoming = active[(active.day + " " + active.slot) > datetime.now().strftime("%Y-%m-%d %H:%M")]
            a, b, c = st.columns(3)
            a.metric("Upcoming appointments", len(upcoming))
            b.metric("Cancellations", int((df.status == "Cancelled").sum()))
            c.metric("Mean estimated no-show risk", f"{upcoming.risk.mean():.0%}" if len(upcoming) else "—")
            st.subheader("Upcoming schedule")
            if len(upcoming):
                st.dataframe(upcoming[["id","reference","advisor","day","slot","topic","channel","risk"]], hide_index=True)
                st.bar_chart(upcoming.groupby("advisor").size().reindex(ADVISORS, fill_value=0))
                selected = st.selectbox("Appointment ID to cancel", upcoming.id.tolist())
                if st.button("Cancel selected appointment"):
                    if cancel(conn, int(selected)):
                        st.rerun()
            else:
                st.info("No upcoming appointments. Book a demonstration appointment to populate this dashboard.")
            st.subheader("Illustrative historical no-show rate by advisor")
            st.bar_chart(history.groupby("advisor")["no_show"].mean())
        with model_tab:
            st.subheader("Logistic regression · holdout results")
            a, b, c = st.columns(3)
            a.metric("ROC-AUC", f"{metrics['ROC-AUC']:.3f}")
            b.metric("Brier score", f"{metrics['Brier score']:.3f}")
            c.metric("Holdout rows", metrics["Holdout size"])
            st.caption("Metrics are computed from synthetic history, not real wealth management clients.")
            st.bar_chart(pd.Series(model.named_steps["logisticregression"].coef_[0], index=FEATURES))
            st.markdown("The model is a demonstration of risk estimation, not a validated operational decision system. Real deployment would need unbiased data, time-based validation, privacy review and monitoring. Never use this score to deny service.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
