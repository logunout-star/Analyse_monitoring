import io
import os
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Monitoring Dashboard", layout="wide")

EXPECTED_COLS = [
    "table_name",
    "dat_int_jour",
    "nombre_ins",
    "nombre_upd",
    "nombre_sup",
    "volumetrie_table",
    "run_ts",
]
NUM_COLS = ["nombre_ins", "nombre_upd", "nombre_sup", "volumetrie_table"]


def fetch_bytes_from_url(url: str, timeout: int = 30) -> bytes:
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    return r.content


def try_read_csv(file_bytes: bytes) -> pd.DataFrame:
    # 1) Try semicolon
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), sep=";", engine="python")
        if df.shape[1] >= 2:
            return df
    except Exception:
        pass

    # 2) Try comma then split if single column
    try:
        df1 = pd.read_csv(io.BytesIO(file_bytes), sep=",", engine="python")
        if df1.shape[1] == 1:
            col0 = df1.columns[0]
            split = df1[col0].astype(str).str.split(";", expand=True)

            header = split.iloc[0].tolist()
            if len(header) >= 2 and any(str(h).strip().lower() in EXPECTED_COLS for h in header):
                split = split.iloc[1:].copy()
                split.columns = [str(h).strip().lower() for h in header]
                return split.reset_index(drop=True)

            split.columns = [f"col_{i}" for i in range(split.shape[1])]
            return split

        return df1
    except Exception:
        pass

    # 3) Last resort: manual split
    text = file_bytes.decode("utf-8", errors="ignore")
    lines = [l for l in text.splitlines() if l.strip()]
    rows = [l.split(";") for l in lines]
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={c: c.lower() for c in df.columns})

    present = [c for c in EXPECTED_COLS if c in df.columns]
    if present:
        df = df[present].copy()

    if "dat_int_jour" in df.columns:
        df["dat_int_jour"] = pd.to_datetime(df["dat_int_jour"], errors="coerce").dt.date

    if "run_ts" in df.columns:
        df["run_ts"] = pd.to_datetime(df["run_ts"], errors="coerce")

    for c in NUM_COLS:
        if c in df.columns:
            df[c] = (
                df[c]
                .astype(str)
                .str.replace("\u00a0", "", regex=False)
                .str.replace(" ", "", regex=False)
                .str.replace(",", ".", regex=False)
            )
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for c in ["nombre_ins", "nombre_upd", "nombre_sup"]:
        if c not in df.columns:
            df[c] = np.nan

    df["moves_total"] = df[["nombre_ins", "nombre_upd", "nombre_sup"]].sum(axis=1, skipna=True)
    df["activity_status"] = np.where(df["moves_total"].fillna(0) > 0, "Active", "Inactive")

    if "dat_int_jour" in df.columns and df["dat_int_jour"].notna().any():
        df["day"] = pd.to_datetime(df["dat_int_jour"], errors="coerce")
    elif "run_ts" in df.columns and df["run_ts"].notna().any():
        df["day"] = df["run_ts"].dt.floor("D")
    else:
        df["day"] = pd.NaT

    return df


def iqr_flags(series: pd.Series, k: float = 1.5) -> pd.Series:
    s = series.dropna()
    if s.empty:
        return pd.Series([False] * len(series), index=series.index)

    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1

    if pd.isna(iqr) or iqr == 0:
        mu = s.mean()
        sd = s.std(ddof=0)
        if pd.isna(sd) or sd == 0:
            return pd.Series([False] * len(series), index=series.index)
        return series > (mu + 3 * sd)

    upper = q3 + k * iqr
    return series > upper


def format_int(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    try:
        return f"{float(x):,.0f}"
    except Exception:
        return "NA"


@st.cache_data(show_spinner=False, ttl=300)
def load_data_from_url(url: str) -> pd.DataFrame:
    b = fetch_bytes_from_url(url)
    raw = try_read_csv(b)
    df = add_derived(normalize_columns(raw))
    return df


# ----------------------------
# UI
# ----------------------------
st.title("Monitoring Reporting Dashboard")

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to",
        ["Executive Overview", "Activity & Volumetry", "Stability & Alerts", "Run & Time Analysis"],
        index=0
    )

    st.divider()
    st.header("CSV Source (URL)")

    # Priority order:
    # 1) Querystring ?csv=
    # 2) Streamlit secrets CSV_URL
    # 3) Environment variable CSV_URL
    # 4) Manual input in UI

    qs = st.query_params
    qs_url = qs.get("csv", None)

    default_url = None
    if qs_url:
        default_url = qs_url
    elif "CSV_URL" in st.secrets:
        default_url = st.secrets["CSV_URL"]
    elif os.getenv("CSV_URL"):
        default_url = os.getenv("CSV_URL")

    csv_url = st.text_input("CSV URL", value=default_url or "", placeholder="https://.../monitoring_run.csv")
    st.caption("Tip: you can open the app with ?csv=https://your-url/file.csv")

    refresh = st.button("Refresh data")

if not csv_url:
    st.info("Provide a CSV URL in the sidebar (or use ?csv= in the app URL).")
    st.stop()

# Reload if requested
if refresh:
    load_data_from_url.clear()

# Load data
try:
    with st.spinner("Loading data from URL..."):
        df = load_data_from_url(csv_url)
except Exception as e:
    st.error("Failed to load CSV from URL. Check that the URL is public and returns a CSV file.")
    st.code(str(e))
    st.stop()

missing = [c for c in EXPECTED_COLS if c not in df.columns]
if missing:
    st.warning(f"Some expected columns are missing. The dashboard still works with available fields. Missing: {', '.join(missing)}")

# ----------------------------
# Filters
# ----------------------------
with st.sidebar:
    st.divider()
    st.header("Filters")

    if "table_name" in df.columns:
        table_list = sorted(df["table_name"].dropna().unique().tolist())
        default_tables = table_list[:100] if len(table_list) > 100 else table_list
        selected_tables = st.multiselect("Tables", table_list, default=default_tables)
    else:
        selected_tables = []

    if "day" in df.columns and df["day"].notna().any():
        min_day = pd.to_datetime(df["day"].min()).date()
        max_day = pd.to_datetime(df["day"].max()).date()
        date_range = st.date_input("Date range", value=(min_day, max_day))
    else:
        date_range = None

    include_inactive = st.checkbox("Include inactive tables", value=True)

# Apply filters
fdf = df.copy()
if "table_name" in fdf.columns and selected_tables:
    fdf = fdf[fdf["table_name"].isin(selected_tables)]

if date_range and "day" in fdf.columns:
    start, end = date_range
    fdf = fdf[(pd.to_datetime(fdf["day"]).dt.date >= start) & (pd.to_datetime(fdf["day"]).dt.date <= end)]

if not include_inactive and "activity_status" in fdf.columns:
    fdf = fdf[fdf["activity_status"] == "Active"]

# Common KPIs
total_tables = fdf["table_name"].nunique() if "table_name" in fdf.columns else len(fdf)
active_tables = int((fdf["activity_status"] == "Active").sum()) if "activity_status" in fdf.columns else None
inactive_tables = int((fdf["activity_status"] == "Inactive").sum()) if "activity_status" in fdf.columns else None

total_ins = fdf["nombre_ins"].sum(skipna=True) if "nombre_ins" in fdf.columns else None
total_upd = fdf["nombre_upd"].sum(skipna=True) if "nombre_upd" in fdf.columns else None
total_del = fdf["nombre_sup"].sum(skipna=True) if "nombre_sup" in fdf.columns else None
total_vol = fdf["volumetrie_table"].sum(skipna=True) if "volumetrie_table" in fdf.columns else None
total_moves = fdf["moves_total"].sum(skipna=True) if "moves_total" in fdf.columns else None


def show_kpi_row():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tables processed", int(total_tables) if pd.notna(total_tables) else "NA")
    c1.metric("Active tables", active_tables if active_tables is not None else "NA")
    c2.metric("Inactive tables", inactive_tables if inactive_tables is not None else "NA")
    c2.metric("Total volumetry (sum)", format_int(total_vol))
    c3.metric("Total INSERTs", format_int(total_ins))
    c3.metric("Total UPDATEs", format_int(total_upd))
    c4.metric("Total DELETEs", format_int(total_del))
    c4.metric("Total movements", format_int(total_moves))


# ----------------------------
# PAGE 1
# ----------------------------
if page == "Executive Overview":
    st.subheader("Executive Overview")
    show_kpi_row()
    st.divider()

    if "day" in fdf.columns and fdf["day"].notna().any():
        daily = (
            fdf.groupby("day", dropna=True)[["nombre_ins", "nombre_upd", "nombre_sup", "moves_total"]]
            .sum(min_count=1)
            .reset_index()
        )
        daily["day"] = pd.to_datetime(daily["day"])

        l, r = st.columns(2)
        fig1 = px.line(daily.sort_values("day"), x="day", y=["nombre_ins", "nombre_upd", "nombre_sup"], markers=True,
                       title="Daily movements (INSERT / UPDATE / DELETE)")
        l.plotly_chart(fig1, use_container_width=True)

        fig2 = px.line(daily.sort_values("day"), x="day", y="moves_total", markers=True, title="Total movements over time")
        r.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No usable date field found for time series charts (dat_int_jour or run_ts).")

    st.divider()
    c1, c2 = st.columns(2)

    if "table_name" in fdf.columns and "volumetrie_table" in fdf.columns:
        top_vol = (
            fdf.groupby("table_name", dropna=True)["volumetrie_table"]
            .max()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        c1.plotly_chart(px.bar(top_vol, x="table_name", y="volumetrie_table", title="Top 10 tables by volumetry"),
                        use_container_width=True)

    if "table_name" in fdf.columns and "moves_total" in fdf.columns:
        top_act = (
            fdf.groupby("table_name", dropna=True)["moves_total"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        c2.plotly_chart(px.bar(top_act, x="table_name", y="moves_total", title="Top 10 tables by total activity"),
                        use_container_width=True)

# ----------------------------
# PAGE 2
# ----------------------------
elif page == "Activity & Volumetry":
    st.subheader("Activity & Volumetry Analysis")
    show_kpi_row()
    st.divider()

    if "day" in fdf.columns and fdf["day"].notna().any():
        daily = (
            fdf.groupby("day", dropna=True)[["nombre_ins", "nombre_upd", "nombre_sup", "moves_total", "volumetrie_table"]]
            .sum(min_count=1)
            .reset_index()
        )
        daily["day"] = pd.to_datetime(daily["day"])

        l, r = st.columns(2)
        l.plotly_chart(
            px.line(daily.sort_values("day"), x="day", y=["nombre_ins", "nombre_upd", "nombre_sup"], markers=True,
                    title="INSERT / UPDATE / DELETE trends by day"),
            use_container_width=True
        )

        if "volumetrie_table" in daily.columns:
            r.plotly_chart(
                px.line(daily.sort_values("day"), x="day", y="volumetrie_table", markers=True,
                        title="Global volumetry evolution (sum)"),
                use_container_width=True
            )
    else:
        st.info("No usable date field found for time series charts (dat_int_jour or run_ts).")

    st.divider()

    if "table_name" in fdf.columns and "day" in fdf.columns and fdf["day"].notna().any():
        by_table_day = (
            fdf.groupby(["table_name", "day"], dropna=True)["moves_total"]
            .sum(min_count=1)
            .reset_index()
        )
        by_table_day["day"] = pd.to_datetime(by_table_day["day"])

        top_tables = (
            fdf.groupby("table_name", dropna=True)["moves_total"]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .index.tolist()
        )
        sub = by_table_day[by_table_day["table_name"].isin(top_tables)]
        st.plotly_chart(
            px.line(sub.sort_values("day"), x="day", y="moves_total", color="table_name", markers=True,
                    title="Top tables: activity over time"),
            use_container_width=True
        )

        pivot = by_table_day.pivot_table(index="table_name", columns="day", values="moves_total", aggfunc="sum", fill_value=0)
        st.caption("Heatmap: activity per table per day (values = total movements)")
        st.dataframe(pivot, use_container_width=True, height=420)

    st.divider()

    if "table_name" in fdf.columns:
        agg = fdf.groupby("table_name", dropna=True).agg(
            days=("day", lambda s: s.nunique() if "day" in fdf.columns else np.nan),
            total_ins=("nombre_ins", "sum"),
            total_upd=("nombre_upd", "sum"),
            total_del=("nombre_sup", "sum"),
            total_moves=("moves_total", "sum"),
            avg_daily_moves=("moves_total", "mean"),
            max_daily_moves=("moves_total", "max"),
            max_volumetry=("volumetrie_table", "max"),
            status=("activity_status", lambda s: "Active" if (s == "Active").any() else "Inactive"),
        ).reset_index()

        agg = agg.sort_values(["total_moves", "max_volumetry"], ascending=False)
        st.subheader("Table-level KPIs")
        st.dataframe(agg, use_container_width=True, height=450)

        st.download_button(
            "Download table KPIs (CSV)",
            data=agg.to_csv(index=False).encode("utf-8"),
            file_name="table_kpis.csv",
            mime="text/csv",
        )

# ----------------------------
# PAGE 3
# ----------------------------
elif page == "Stability & Alerts":
    st.subheader("Stability, Quality & Alerts")
    show_kpi_row()
    st.divider()

    alerts = pd.DataFrame()

    if "table_name" in fdf.columns and "day" in fdf.columns and fdf["day"].notna().any():
        base = fdf.copy()
        base["day"] = pd.to_datetime(base["day"])

        grp = (
            base.groupby(["table_name", "day"], dropna=True)[
                ["nombre_ins", "nombre_upd", "nombre_sup", "moves_total", "volumetrie_table"]
            ]
            .sum(min_count=1)
            .reset_index()
            .sort_values(["table_name", "day"])
        )

        grp["moves_delta"] = grp.groupby("table_name")["moves_total"].diff()
        grp["vol_delta"] = grp.groupby("table_name")["volumetrie_table"].diff()

        grp["flag_spike_moves"] = grp.groupby("table_name")["moves_total"].transform(lambda s: iqr_flags(s, k=1.5))
        grp["flag_spike_vol"] = grp.groupby("table_name")["volumetrie_table"].transform(lambda s: iqr_flags(s, k=1.5))
        grp["flag_drop_to_zero"] = (grp["moves_total"].fillna(0) == 0) & (grp.groupby("table_name")["moves_total"].shift(1).fillna(0) > 0)
        grp["flag_abnormal_deletes"] = grp.groupby("table_name")["nombre_sup"].transform(lambda s: iqr_flags(s.abs(), k=1.5))

        def reason(r):
            reasons = []
            if bool(r.get("flag_drop_to_zero")):
                reasons.append("Drop to zero activity (previous day > 0)")
            if bool(r.get("flag_spike_moves")):
                reasons.append("Activity spike (outlier)")
            if bool(r.get("flag_spike_vol")):
                reasons.append("Volumetry spike (outlier)")
            if bool(r.get("flag_abnormal_deletes")):
                reasons.append("Abnormal deletes (outlier)")
            return "; ".join(reasons)

        mask = grp[["flag_spike_moves", "flag_spike_vol", "flag_drop_to_zero", "flag_abnormal_deletes"]].any(axis=1)
        alert_rows = grp[mask].copy()

        if not alert_rows.empty:
            alert_rows["reason"] = alert_rows.apply(reason, axis=1)
            alerts = alert_rows[
                ["table_name", "day", "moves_total", "moves_delta", "volumetrie_table", "vol_delta", "nombre_sup", "reason"]
            ].sort_values(["day", "table_name"], ascending=[False, True])

    if alerts.empty:
        st.write("No alerts detected with current filters and available history.")
    else:
        st.dataframe(alerts, use_container_width=True, height=450)
        st.download_button(
            "Download alerts (CSV)",
            data=alerts.to_csv(index=False).encode("utf-8"),
            file_name="alerts.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("RUN Recommendations (auto)")
    st.write(
        "- Prioritize tables flagged for drop-to-zero or repeated spikes.\n"
        "- If abnormal deletes occur, validate upstream purge/reload logic.\n"
        "- If volumetry spikes occur, validate source delivery, duplication, or partition/purge behavior.\n"
        "- Turn these rules into automated alerts in your scheduler/monitoring tool."
    )

# ----------------------------
# PAGE 4
# ----------------------------
else:
    st.subheader("Run & Time Analysis")
    show_kpi_row()
    st.divider()

    if "run_ts" not in fdf.columns or fdf["run_ts"].isna().all():
        st.info("No usable run_ts found to analyze run execution times.")
    else:
        rt = fdf.copy()
        rt = rt[rt["run_ts"].notna()].copy()
        rt["run_date"] = rt["run_ts"].dt.floor("D")
        rt["run_hour"] = rt["run_ts"].dt.hour

        c1, c2 = st.columns(2)
        c1.plotly_chart(px.histogram(rt, x="run_hour", title="Run execution hour distribution"), use_container_width=True)

        if "moves_total" in rt.columns and rt["moves_total"].notna().any():
            c2.plotly_chart(
                px.scatter(rt, x="run_ts", y="moves_total", title="Run timestamp vs activity volume",
                           hover_data=[c for c in ["table_name"] if c in rt.columns]),
                use_container_width=True
            )

        st.divider()

        daily_runs = rt.groupby("run_date")["run_ts"].agg(["min", "max", "count"]).reset_index()
        daily_runs["span_minutes"] = (daily_runs["max"] - daily_runs["min"]).dt.total_seconds() / 60.0
        st.subheader("Daily run window summary")
        st.dataframe(daily_runs.sort_values("run_date", ascending=False), use_container_width=True, height=350)
