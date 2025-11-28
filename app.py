# app.py
import streamlit as st
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

# ----------------------------
# 1) Synthetic logs generator (creates deterministic "ground truth" leak labels)
# ----------------------------
def generate_logs(n_users=50, n_events=3000, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    users = [f"user_{i}" for i in range(1, n_users+1)]
    actions = ["READ", "WRITE", "UPLOAD", "DOWNLOAD", "DELETE", "SHARE"]
    file_types = ["txt", "csv", "pdf", "docx", "jpg", "png", "dbdump"]
    rows = []
    start_time = datetime.utcnow()

    for i in range(n_events):
        u = random.choice(users)
        # spread timestamps across 24 hours for better timeline plotting
        t = start_time + timedelta(seconds=random.randint(0, 60*60*24))
        action = random.choice(actions)
        ft = random.choice(file_types)
        size = int(10 ** random.uniform(1, 6))

        # Decide if file is sensitive
        sensitive = 1 if ft in ["dbdump", "csv", "docx"] else 0

        # Ground-truth leak rule: sensitive file + risky action OR very large transfer of sensitive file
        leak = 1 if (sensitive and action in ["SHARE", "UPLOAD", "DOWNLOAD"]) else 0
        if sensitive and size > 200_000:  # large sensitive transfer always suspicious
            leak = 1

        rows.append({
            "event_id": i,
            "user": u,
            "time": t,
            "action": action,
            "file": ft,
            "bytes": size,
            "sensitive": sensitive,
            "label": leak
        })

    df = pd.DataFrame(rows)
    # sort for nicer presentation
    df = df.sort_values("time").reset_index(drop=True)
    return df

# ----------------------------
# 2) Feature engineering helpers
# ----------------------------
def prepare_tabular_features(df):
    # simple numeric features for RF/IF
    X = pd.DataFrame({
        "bytes_log": np.log1p(df["bytes"].values),
        "sensitive": df["sensitive"].astype(int).values,
        "action_share": (df["action"] == "SHARE").astype(int),
        "action_upload": (df["action"] == "UPLOAD").astype(int),
        "action_download": (df["action"] == "DOWNLOAD").astype(int),
    })
    return X

def build_sequences(df, max_seq_len=8):
    # Build per-event sequence windows (last max_seq_len events for same user), padded on left.
    # Sequence features: bytes_log, sensitive, action_onehots (share/upload/download)
    df = df.sort_values(["user","time"]).reset_index(drop=True)
    seqs = []
    seq_labels = []
    for user, g in df.groupby("user"):
        g = g.sort_values("time").reset_index(drop=True)
        features = np.vstack([
            np.log1p(g["bytes"].values),
            g["sensitive"].astype(int).values,
            (g["action"]=="SHARE").astype(int).values,
            (g["action"]=="UPLOAD").astype(int).values,
            (g["action"]=="DOWNLOAD").astype(int).values
        ]).T  # shape (n_events_user, n_features)
        for idx in range(len(g)):
            start = max(0, idx - max_seq_len + 1)
            seq = features[start:idx+1]
            if seq.shape[0] < max_seq_len:
                pad = np.zeros((max_seq_len - seq.shape[0], seq.shape[1]), dtype=float)
                seq = np.vstack([pad, seq])
            seqs.append(seq)
            seq_labels.append(int(g.loc[idx, "label"]))
    seqs = np.array(seqs)  # (n_total_events, max_seq_len, n_features)
    seq_labels = np.array(seq_labels)
    return seqs, seq_labels

# ----------------------------
# 3) Models: train RF, LSTM, IsolationForest
# ----------------------------
@st.cache_data(show_spinner=False)
def train_models(df):
    # Prepare features
    X = prepare_tabular_features(df)
    y = df["label"].values

    # Train/test split (stratify to keep leak ratio)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index.values, test_size=0.25, random_state=42, stratify=y
    )

    # Random Forest (supervised)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    # Isolation Forest (unsupervised): train on normal events only (label==0 from training set)
    normal_mask = (y_train == 0)
    if normal_mask.sum() < 10:
        # fallback: train on whole training set if not enough normals (rare in synthetic case)
        iso = IsolationForest(random_state=42, contamination=0.01)
        iso.fit(X_train)
    else:
        iso = IsolationForest(random_state=42, contamination=0.01)
        iso.fit(X_train[normal_mask])

    # LSTM (sequence model)
    seqs, seq_labels = build_sequences(df, max_seq_len=8)
    # We split sequences the same way by original event index: use idx_test to find which sequences belong to test
    # Simplification: split sequences randomly (but stratify by label) - acceptable for demo
    s_train, s_test, sy_train, sy_test = train_test_split(seqs, seq_labels, test_size=0.25, random_state=42, stratify=seq_labels)
    # Normalize sequence numeric columns (only bytes_log column needs scaling)
    # We'll scale bytes_log across all sequences
    bytes_vals = s_train[:,:,0].reshape(-1,1)
    scaler = StandardScaler()
    scaler.fit(bytes_vals)
    # apply scaling
    s_train[:,:,0] = scaler.transform(s_train[:,:,0].reshape(-1,1)).reshape(s_train[:,:,0].shape)
    s_test[:,:,0] = scaler.transform(s_test[:,:,0].reshape(-1,1)).reshape(s_test[:,:,0].shape)

    # Build simple LSTM model
    tf.keras.backend.clear_session()
    input_shape = (s_train.shape[1], s_train.shape[2])
    lstm = models.Sequential([
        layers.Masking(mask_value=0., input_shape=input_shape),
        layers.LSTM(64),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ])
    lstm.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    es = callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    lstm.fit(s_train, sy_train, validation_split=0.1, epochs=12, batch_size=128, callbacks=[es], verbose=0)

    # Package objects and test indices mapping
    trained = {
        "rf": rf,
        "iso": iso,
        "lstm": lstm,
        "scaler": scaler
    }
    return trained

# ----------------------------
# 4) Scoring pipeline: apply models to all events and combine decisions
# ----------------------------
def score_events(df, models, rf_thresh=0.5, iso_thresh=None, lstm_thresh=0.5):
    X = prepare_tabular_features(df)
    # RF probabilities
    rf = models["rf"]
    rf_prob = rf.predict_proba(X)[:,1]
    rf_flag = (rf_prob >= rf_thresh).astype(int)

    # IsolationForest anomaly score (negative means more anomalous)
    iso = models["iso"]
    iso_score = iso.decision_function(X)  # higher == less anomalous
    # convert to flag: anomalies are lower scores; choose threshold as quantile
    if iso_thresh is None:
        # mark bottom 1% as anomaly by default
        threshold = np.percentile(iso_score, 1)
    else:
        threshold = iso_thresh
    iso_flag = (iso_score < threshold).astype(int)

    # LSTM: need sequences
    seqs, seq_labels = build_sequences(df, max_seq_len=8)
    # scale bytes feature using trained scaler
    scaler = models["scaler"]
    seqs[:,:,0] = scaler.transform(seqs[:,:,0].reshape(-1,1)).reshape(seqs[:,:,0].shape)

    lstm = models["lstm"]
    lstm_prob = lstm.predict(seqs, batch_size=1024, verbose=0).ravel()
    lstm_flag = (lstm_prob >= lstm_thresh).astype(int)

    # NOTE: seqs were built per-event in the same order as df grouping; ensure alignment:
    # Our build_sequences walks users in same order as df sorted by time and groups - should align to df sorted by user/time.
    # To be safe, rebuild df_used order that matches sequences building:
    df_sorted = df.sort_values(["user","time"]).reset_index(drop=True)
    # We want flags in the same order as original df rows. We'll create a column "seq_index" mapping.
    # For simplicity in this demo we will assume df_sorted index ordering matches sequences order and then map back.
    # Create DataFrame of seq flags in the same sorted order:
    seq_flags_df = pd.DataFrame({
        "lstm_flag": lstm_flag,
        "lstm_prob": lstm_prob
    })
    seq_flags_df["user_time_idx"] = range(len(seq_flags_df))
    # Now build mapping from df_sorted to original df positions
    df_sorted = df_sorted.reset_index().rename(columns={"index": "orig_index"})
    # Add seq_flags to df_sorted
    # seq_flags_df length equals df_sorted length
    if len(seq_flags_df) == len(df_sorted):
        df_sorted = pd.concat([df_sorted, seq_flags_df.reset_index(drop=True)], axis=1)
    else:
        # fallback: align by matching counts per user (shouldn't happen in this controlled demo)
        df_sorted["lstm_flag"] = 0
        df_sorted["lstm_prob"] = 0.0

    # Now move flags back to original df order using orig_index
    df_sorted = df_sorted.sort_values("orig_index")
    lstm_flag_aligned = df_sorted["lstm_flag"].values if "lstm_flag" in df_sorted else np.zeros(len(df))
    lstm_prob_aligned = df_sorted["lstm_prob"].values if "lstm_prob" in df_sorted else np.zeros(len(df))

    # Compose final flags and dataframe
    df_result = df.copy().reset_index(drop=True)
    df_result["rf_prob"] = rf_prob
    df_result["rf_flag"] = rf_flag
    df_result["iso_score"] = iso_score
    df_result["iso_flag"] = iso_flag
    df_result["lstm_prob"] = lstm_prob_aligned
    df_result["lstm_flag"] = lstm_flag_aligned

    # Combine: mark leak if any model flags it (OR). You can change to majority vote if you want.
    df_result["pred_leak"] = ((df_result["rf_flag"] + df_result["iso_flag"] + df_result["lstm_flag"]) >= 1).astype(int)

    # For transparency, store which model(s) flagged
    def model_contrib(row):
        models_list = []
        if row["rf_flag"]: models_list.append("RF")
        if row["lstm_flag"]: models_list.append("LSTM")
        if row["iso_flag"]: models_list.append("ISO")
        return ",".join(models_list) if models_list else "None"

    df_result["flagged_by"] = df_result.apply(model_contrib, axis=1)
    return df_result

# ----------------------------
# 5) Streamlit UI
# ----------------------------
def main():
    st.set_page_config(layout="wide", page_title="Leakage Detection (RF + LSTM + IsolationForest)")
    st.title("🔬 Leakage Detection — RF + LSTM + IsolationForest")
    st.write("This demo trains three models on synthetic logs and uses them together to detect leakage events. It shows all logs first, then detected leaking users and details. Models are trained on simulated labels (rule-based ground truth).")

    st.sidebar.header("Settings")
    n_users = st.sidebar.slider("Number of users", min_value=10, max_value=200, value=50, step=10)
    n_events = st.sidebar.slider("Number of events", min_value=500, max_value=10000, value=3000, step=500)
    rf_thresh = st.sidebar.slider("RF decision probability threshold", 0.0, 1.0, 0.5, 0.05)
    lstm_thresh = st.sidebar.slider("LSTM decision probability threshold", 0.0, 1.0, 0.5, 0.05)
    iso_quantile = st.sidebar.slider("IsolationForest anomaly quantile (lower means stricter)", 0.1, 5.0, 1.0, 0.1)  # percent

    if st.button("🚨 Generate, Train & Detect"):
        with st.spinner("Generating logs and training models (may take a short while)..."):
            df = generate_logs(n_users=n_users, n_events=n_events, seed=42)

            # Train models (cached)
            models = train_models(df)

            # Compute iso threshold as percentile of decision scores on training-like data: use all data for quick demo
            X_all = prepare_tabular_features(df)
            iso_scores = models["iso"].decision_function(X_all)
            # threshold at given quantile percent (e.g., iso_quantile=1.0 means bottom 1%)
            q = max(min(iso_quantile, 100.0), 0.1)  # clamp
            iso_threshold = np.percentile(iso_scores, q)

            # Score all events
            df_scored = score_events(df, models, rf_thresh=rf_thresh, iso_thresh=iso_threshold, lstm_thresh=lstm_thresh)

        # Step 1: Show all logs
        st.subheader("🗂️ All Activity Logs (including model scores)")
        st.dataframe(df_scored[["event_id","time","user","action","file","bytes","sensitive","label","rf_prob","lstm_prob","iso_score","pred_leak","flagged_by"]].sort_values("time"))

        # Step 2: Show detected leaking users only
        leaking_df = df_scored[df_scored["pred_leak"] == 1]
        if leaking_df.empty:
            st.success("✅ No leaks detected by the models on this run.")
        else:
            st.error(f"⚠️ {len(leaking_df['user'].unique())} users flagged for potential leaks ({len(leaking_df)} events).")
            leak_summary = leaking_df.groupby("user").size().reset_index(name="Leak Events").sort_values("Leak Events", ascending=False)
            st.table(leak_summary)

            # Details per user
            st.subheader("🔎 Detected Leak Details")
            for user, group in leaking_df.groupby("user"):
                st.markdown(f"**{user}** — {len(group)} flagged events — flagged by: {', '.join(sorted(group['flagged_by'].unique()))}")
                # Show what they leaked
                details = group.groupby(["file","action","flagged_by"]).size().reset_index(name="Count").sort_values("Count", ascending=False)
                st.dataframe(details)

            # Timeline visualization with filter
            st.subheader("📈 Leak Timeline")
            user_list = ["All Users"] + sorted(leaking_df["user"].unique().tolist())
            selected_user = st.selectbox("Filter by User", user_list, key="timeline_user")
            if selected_user != "All Users":
                plot_df = leaking_df[leaking_df["user"] == selected_user]
            else:
                plot_df = leaking_df

            if not plot_df.empty:
                chart = alt.Chart(plot_df).mark_circle(size=80).encode(
                    x=alt.X("time:T", title="Time"),
                    y=alt.Y("user:N", title="User"),
                    color=alt.Color("action:N", title="Action"),
                    tooltip=["user","time","action","file","flagged_by"]
                ).interactive()
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("No leak events to show on the timeline for the selected user.")

        # Notifications (simulate sending only to flagged users)
        st.subheader("📢 Notifications (simulated)")
        if leaking_df.empty:
            st.info("No notifications — no leaks.")
        else:
            for user in sorted(leaking_df["user"].unique()):
                st.warning(f"Notification simulated: Sent to **{user}** — Please review flagged activity.")

        # Short evaluation summary (human-friendly)
        st.subheader("📝 Summary (plain language)")
        total_events = len(df_scored)
        total_flagged = len(leaking_df)
        pct_flagged = (total_flagged / total_events) * 100
        st.write(f"- Total events analyzed: **{total_events}**")
        st.write(f"- Events flagged as suspicious: **{total_flagged}** ({pct_flagged:.2f}% of events)")
        st.write("- Note: RF & LSTM are supervised and trained on the simulated rule-based labels. IsolationForest finds anomalies without labels.")
        st.info("Tip: Use higher RF/LSTM thresholds or a lower IsolationForest quantile to reduce false positives, or lower them to be more sensitive.")

if __name__ == "__main__":
    main()
