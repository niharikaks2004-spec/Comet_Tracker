"""
🌌 Asteroid & Comet Close Approach Explorer  ·  Enhanced Edition
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Live data    : NASA JPL CNEOS CAD API
Alerts       : In-app notification centre (session-persistent)
Comparison   : Side-by-side multi-body analysis
"""

import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import json
import math

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BODY_CODES = {
    "Mercury": "Merc",  "Venus":   "Venus",
    "Earth":   "Earth", "Mars":    "Mars",
    "Jupiter": "Juptr", "Saturn":  "Satrn",
    "Uranus":  "Urnus", "Neptune": "Neptn",
    "Moon":    "Moon",
}
BODY_EMOJIS = {
    "Mercury": "☿", "Venus": "♀",  "Earth":   "🌍",
    "Mars":    "♂", "Jupiter": "♃", "Saturn":  "♄",
    "Uranus":  "⛢", "Neptune": "♆", "Moon":    "🌕",
}
T = {
    "bg": "#0a0e1a", "card": "#111827", "accent": "#6366f1",
    "accent2": "#06b6d4", "accent3": "#f59e0b", "text": "#e2e8f0",
    "sub": "#94a3b8", "border": "#1e293b", "danger": "#ef4444", "ok": "#10b981",
    "purple": "#a855f7", "pink": "#ec4899",
}

BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.8)",
    font=dict(color="#e2e8f0", family="Inter, sans-serif"),
    xaxis=dict(gridcolor="#1e293b", linecolor="#1e293b"),
    yaxis=dict(gridcolor="#1e293b", linecolor="#1e293b"),
    margin=dict(t=55, b=40, l=40, r=20),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#1e293b"),
)

# Moon's distance in AU (for LD conversion reference)
MOON_DIST_AU = 0.00257

# ─────────────────────────────────────────────────────────────────────────────
#  DATA LAYER
# ─────────────────────────────────────────────────────────────────────────────
def fetch_close_approaches(body_code="Earth", date_min="now", date_max="+60",
                           dist_max="0.05", dist_unit="AU", limit=500,
                           object_type="NEO"):
    url = "https://ssd-api.jpl.nasa.gov/cad.api"
    params = {
        "body": body_code, "date-min": date_min, "date-max": date_max,
        "dist-max": f"{dist_max}{dist_unit}", "limit": limit, "fullname": "true",
    }
    if object_type == "NEO":
        params["neo"] = "true"
    elif object_type == "Comet":
        params["kind"] = "c"

    try:
        r = requests.get(url, params=params, timeout=25)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.HTTPError as e:
        st.error(f"⚠️ HTTP error: {e}")
        try:
            detail = r.json()
            st.error(f"Details: {detail}")
        except Exception:
            pass
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"⚠️ Network error: {e}")
        return None


def parse_data(raw, label=None):
    if not raw or int(raw.get("count", 0)) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(raw.get("data", []), columns=raw.get("fields", []))
    df["cd"]    = pd.to_datetime(df["cd"],   format="%Y-%b-%d %H:%M", errors="coerce")
    df["dist"]  = pd.to_numeric(df["dist"],  errors="coerce")
    df["v_rel"] = pd.to_numeric(df["v_rel"], errors="coerce")
    df["v_inf"] = pd.to_numeric(df["v_inf"], errors="coerce")
    if "h" in df.columns:
        df["h"] = pd.to_numeric(df["h"], errors="coerce")
    if label:
        df["object_type"] = label
    return df


def fetch_combined(body_code, date_min_str, date_max_str, dist_max, dist_unit, limit):
    neo   = parse_data(fetch_close_approaches(body_code, date_min_str, date_max_str,
                                              dist_max, dist_unit, limit, "NEO"),   "NEO")
    comet = parse_data(fetch_close_approaches(body_code, date_min_str, date_max_str,
                                              dist_max, dist_unit, limit, "Comet"), "Comet")
    out = pd.concat([neo, comet], ignore_index=True)
    out.drop_duplicates(subset=["des", "cd"], keep="first", inplace=True)
    return out



# ─────────────────────────────────────────────────────────────────────────────
#  MULTI-BODY COMPARISON TAB  (NEW)
# ─────────────────────────────────────────────────────────────────────────────
def render_comparison_tab(dist_unit):
    st.markdown(f"""
    <div style="background:{T['card']};border:1px solid {T['border']};border-radius:12px;
                padding:1.2rem 1.5rem;margin-bottom:1.5rem;">
      <h4 style="margin:0 0 .4rem;color:{T['accent2']};">🪐 Multi-Body Comparison</h4>
      <p style="margin:0;color:{T['sub']};font-size:.9rem;line-height:1.7;">
        Fetch close-approach statistics for multiple bodies simultaneously and compare them
        side-by-side. Select up to 5 bodies, then click <strong style="color:{T['text']};">
        Run Comparison</strong>.
      </p>
    </div>
    """, unsafe_allow_html=True)

    selected = st.multiselect(
        "Select bodies to compare",
        list(BODY_CODES.keys()),
        default=["Earth", "Mars", "Venus"],
        max_selections=5,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        cmp_dist_max  = st.text_input("Max Distance", "0.05", key="cmp_dmax")
    with c2:
        cmp_dist_unit = st.selectbox("Unit", ["AU", "LD"], key="cmp_dunit")
    with c3:
        cmp_days      = st.slider("Days window", 30, 730, 180, 30, key="cmp_days")

    run = st.button("🔭 Run Comparison", use_container_width=True, key="cmp_run")
    if not run:
        return

    today        = datetime.today()
    cmp_date_min = today.strftime("%Y-%m-%d")
    cmp_date_max = (today + timedelta(days=cmp_days)).strftime("%Y-%m-%d")

    results = {}
    with st.spinner("Fetching data for all selected bodies…"):
        for body in selected:
            code = BODY_CODES[body]
            df_b = fetch_combined(code, cmp_date_min, cmp_date_max,
                                  cmp_dist_max, cmp_dist_unit, 500)
            results[body] = df_b

    if not any(not df_b.empty for df_b in results.values()):
        st.warning("No data returned for any selected body. Try wider parameters.")
        return

    # Summary table
    rows = []
    for body, df_b in results.items():
        if df_b.empty:
            rows.append({"Body": f"{BODY_EMOJIS.get(body,'')} {body}",
                         "Count": 0, "Closest": "—", "Fastest (km/s)": "—", "Avg Dist": "—"})
        else:
            rows.append({
                "Body":            f"{BODY_EMOJIS.get(body,'')} {body}",
                "Count":           len(df_b),
                "Closest":         f"{df_b['dist'].min():.4f}",
                "Fastest (km/s)":  f"{df_b['v_rel'].max():.1f}",
                "Avg Dist":        f"{df_b['dist'].mean():.4f}",
            })
    st.dataframe(pd.DataFrame(rows).set_index("Body"), use_container_width=True)

    # Combined bar chart: count per body
    count_df = pd.DataFrame({"Body": list(results.keys()),
                              "Count": [len(v) for v in results.values()]})
    fig = px.bar(count_df, x="Body", y="Count",
                 title="Close Approach Count per Body",
                 color="Body",
                 color_discrete_sequence=px.colors.qualitative.Bold)
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)

    # Closest dist bar
    dist_df = pd.DataFrame({"Body": list(results.keys()),
                             "Closest": [df_b["dist"].min() if not df_b.empty else np.nan
                                         for df_b in results.values()]})
    fig2 = px.bar(dist_df, x="Body", y="Closest",
                  title=f"Minimum Distance per Body ({cmp_dist_unit})",
                  color="Body",
                  color_discrete_sequence=px.colors.qualitative.Bold)
    fig2.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig2, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  NOTIFICATION / ALERT SYSTEM
# ─────────────────────────────────────────────────────────────────────────────
def init_notifications():
    for key, default in [("alerts", []), ("notif_inbox", []), ("notif_unseen", 0)]:
        if key not in st.session_state:
            st.session_state[key] = default


def scan_and_fire(df, dist_unit):
    """Match loaded data against saved alert rules; push hits to inbox."""
    if df.empty:
        return
    fired = 0
    for alert in st.session_state["alerts"]:
        if not alert.get("active", True):
            continue
        mask = df["dist"] <= float(alert["max_dist"])
        if alert.get("type_filter") and "object_type" in df.columns:
            mask = mask & (df["object_type"] == alert["type_filter"])
        if alert.get("date_from"):
            mask = mask & (df["cd"] >= pd.Timestamp(alert["date_from"]))
        if alert.get("date_to"):
            mask = mask & (df["cd"] <= pd.Timestamp(alert["date_to"]))
        if alert.get("min_risk") and "risk_score" in df.columns:
            mask = mask & (df["risk_score"] >= float(alert["min_risk"]))

        existing_ids = {n["id"] for n in st.session_state["notif_inbox"]}
        for _, row in df[mask].iterrows():
            note_id = f"{alert['id']}_{row['des']}_{str(row['cd'])}"
            if note_id in existing_ids:
                continue
            st.session_state["notif_inbox"].append({
                "id":         note_id,
                "alert_name": alert["name"],
                "des":        row["des"],
                "cd":         str(row["cd"]),
                "dist":       round(float(row["dist"]), 6),
                "v_rel":      (round(float(row["v_rel"]), 2)
                               if pd.notna(row.get("v_rel")) else None),
                "risk_score": (round(float(row["risk_score"]), 1)
                               if "risk_score" in row and pd.notna(row.get("risk_score")) else None),
                "unit":       dist_unit,
                "ts":         datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
                "read":       False,
            })
            fired += 1
    if fired:
        st.session_state["notif_unseen"] = (
            st.session_state.get("notif_unseen", 0) + fired
        )


def render_notification_tab(dist_unit):
    init_notifications()

    st.markdown(f"""
    <div style="background:{T['card']};border:1px solid {T['border']};border-radius:12px;
                padding:1.2rem 1.5rem;margin-bottom:1.5rem;">
      <h4 style="margin:0 0 .4rem;color:{T['accent']};">🔔 How alerts work</h4>
      <p style="margin:0;color:{T['sub']};font-size:.9rem;line-height:1.7;">
        Define threshold rules below. Every time you <strong style="color:{T['text']};">
        fetch new data</strong>, the engine scans it against your active rules and delivers
        matched events to your <strong style="color:{T['text']};">In-App Inbox</strong>
        instantly — no email required. Rules are session-persistent.
      </p>
    </div>
    """, unsafe_allow_html=True)

    col_rules, col_inbox = st.columns([1, 1], gap="large")

    # ── Rule builder ─────────────────────────────────────────────────────────
    with col_rules:
        st.markdown("#### ➕ Create Alert Rule")
        with st.form("alert_form", clear_on_submit=True):
            rule_name   = st.text_input("Rule name", placeholder="e.g. Very close NEO")
            max_dist    = st.number_input(
                f"Max distance ({dist_unit})", min_value=0.0001,
                max_value=10.0, value=0.05, step=0.001, format="%.4f",
            )
            type_filter = st.selectbox("Object type", ["Any", "NEO", "Comet"])
            min_risk    = st.slider("Min risk score (0 = any)", 0, 100, 0, 5)
            d_from = st.date_input("Date from (optional)", value=None, key="af_from")
            d_to   = st.date_input("Date to   (optional)", value=None, key="af_to")
            submitted = st.form_submit_button("💾 Save Rule", use_container_width=True)

        if submitted:
            if not rule_name.strip():
                st.error("Please name the rule.")
            else:
                st.session_state["alerts"].append({
                    "id":          (f"r{len(st.session_state['alerts'])+1}_"
                                    f"{datetime.utcnow().timestamp():.0f}"),
                    "name":        rule_name.strip(),
                    "max_dist":    max_dist,
                    "dist_unit":   dist_unit,
                    "type_filter": None if type_filter == "Any" else type_filter,
                    "min_risk":    min_risk if min_risk > 0 else None,
                    "date_from":   str(d_from) if d_from else None,
                    "date_to":     str(d_to)   if d_to   else None,
                    "active":      True,
                    "created":     datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
                })
                st.success(f"✅ Rule **{rule_name}** saved!")
                st.rerun()

        # Saved rules list
        if st.session_state["alerts"]:
            st.markdown(f"#### 📋 Saved Rules ({len(st.session_state['alerts'])})")
            for i, rule in enumerate(st.session_state["alerts"]):
                sc  = T["ok"] if rule["active"] else T["sub"]
                stx = "Active" if rule["active"] else "Paused"
                risk_badge = (f"&nbsp;·&nbsp; risk ≥ {rule['min_risk']}"
                              if rule.get("min_risk") else "")
                st.markdown(f"""
                <div style="background:{T['bg']};border:1px solid {T['border']};
                            border-radius:10px;padding:.8rem 1rem;margin-bottom:.5rem;">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="color:{T['text']};">{rule['name']}</strong>
                    <span style="color:{sc};font-size:.78rem;background:rgba(0,0,0,.3);
                                 padding:2px 8px;border-radius:20px;">{stx}</span>
                  </div>
                  <div style="color:{T['sub']};font-size:.82rem;margin-top:.3rem;">
                    dist ≤ {rule['max_dist']} {rule['dist_unit']} &nbsp;·&nbsp;
                    type: {rule['type_filter'] or 'Any'}{risk_badge} &nbsp;·&nbsp;
                    {rule['created']}
                  </div>
                </div>
                """, unsafe_allow_html=True)
                b1, b2 = st.columns(2)
                with b1:
                    lbl = "⏸ Pause" if rule["active"] else "▶ Resume"
                    if st.button(lbl, key=f"tog_{i}", use_container_width=True):
                        st.session_state["alerts"][i]["active"] = not rule["active"]
                        st.rerun()
                with b2:
                    if st.button("🗑 Delete", key=f"del_{i}", use_container_width=True):
                        st.session_state["alerts"].pop(i)
                        st.rerun()
        else:
            st.info("No rules yet. Create one above.")

    # ── Inbox ────────────────────────────────────────────────────────────────
    with col_inbox:
        unread = sum(1 for n in st.session_state["notif_inbox"] if not n["read"])
        badge  = (f'<span style="background:{T["danger"]};color:white;font-size:.75rem;'
                  f'padding:2px 8px;border-radius:20px;">{unread} unread</span>') if unread else ""
        st.markdown(f"#### 📬 Inbox {badge}", unsafe_allow_html=True)

        if not st.session_state["notif_inbox"]:
            st.info("Inbox is empty. Fetch data with active rules to see matches here.")
        else:
            a1, a2 = st.columns(2)
            with a1:
                if st.button("✅ Mark all read", use_container_width=True):
                    for n in st.session_state["notif_inbox"]:
                        n["read"] = True
                    st.session_state["notif_unseen"] = 0
                    st.rerun()
            with a2:
                if st.button("🗑 Clear inbox", use_container_width=True):
                    st.session_state["notif_inbox"]  = []
                    st.session_state["notif_unseen"] = 0
                    st.rerun()

            for notif in reversed(st.session_state["notif_inbox"]):
                border   = T["accent"] if not notif["read"] else T["border"]
                dot      = f'<span style="color:{T["accent"]};">● </span>' if not notif["read"] else ""
                vrel_str = f"{notif['v_rel']} km/s" if notif.get("v_rel") else "n/a"
                risk_str = (f"&nbsp;·&nbsp; ⚠️ Risk: {notif['risk_score']}"
                            if notif.get("risk_score") else "")
                notif["read"] = True
                st.markdown(f"""
                <div style="background:{T['card']};border:1px solid {border};
                            border-radius:10px;padding:.85rem 1rem;margin-bottom:.6rem;">
                  <div style="font-weight:600;color:{T['text']};">{dot}{notif['des']}</div>
                  <div style="color:{T['sub']};font-size:.82rem;margin-top:.25rem;">
                    📅 {notif['cd'][:16]} &nbsp;·&nbsp;
                    📏 {notif['dist']} {notif['unit']} &nbsp;·&nbsp;
                    ⚡ {vrel_str}{risk_str}
                  </div>
                  <div style="color:{T['sub']};font-size:.75rem;margin-top:.2rem;">
                    Rule: <em>{notif['alert_name']}</em> &nbsp;·&nbsp; {notif['ts']}
                  </div>
                </div>
                """, unsafe_allow_html=True)
        st.session_state["notif_unseen"] = 0


# ─────────────────────────────────────────────────────────────────────────────
#  STANDARD CHARTS
# ─────────────────────────────────────────────────────────────────────────────
def chart_scatter(df, body, dist_unit, add_trendline):
    color_col = "object_type" if "object_type" in df.columns else None
    trendline = None
    if add_trendline:
        try:
            import statsmodels.api  # noqa
            trendline = "ols"
        except ImportError:
            st.warning("⚠️ `statsmodels` not installed — trendline disabled.")

    fig = px.scatter(
        df, x="cd", y="dist", color=color_col,
        hover_data=["des", "v_rel", "v_inf"],
        labels={"cd": "Date", "dist": f"Distance ({dist_unit})",
                "des": "Designation", "v_rel": "V_rel (km/s)", "v_inf": "V∞ (km/s)"},
        title=f"Close Approaches to {body} — Distance over Time",
        trendline=trendline,
        color_discrete_sequence=["#6366f1", "#06b6d4"],
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_traces(marker=dict(size=8, opacity=0.85,
                                  line=dict(width=0.5, color="#1e293b")))
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def chart_velocity_histogram(df):
    color_col = "object_type" if "object_type" in df.columns else None
    fig = px.histogram(df, x="v_rel", nbins=30,
                       color=color_col,
                       title="Relative Velocity Distribution",
                       labels={"v_rel": "Relative Velocity (km/s)"},
                       color_discrete_sequence=["#6366f1", "#06b6d4"])
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def chart_distance_histogram(df, dist_unit):
    color_col = "object_type" if "object_type" in df.columns else None
    fig = px.histogram(df, x="dist", nbins=30,
                       color=color_col,
                       title=f"Distance Distribution ({dist_unit})",
                       labels={"dist": f"Distance ({dist_unit})"},
                       color_discrete_sequence=["#06b6d4", "#6366f1"])
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def chart_monthly_heatmap(df):
    df2 = df.copy()
    df2["year"]  = df2["cd"].dt.year
    df2["month"] = df2["cd"].dt.month
    heat  = df2.groupby(["year", "month"]).size().reset_index(name="count")
    pivot = heat.pivot(index="year", columns="month", values="count").fillna(0)
    months = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot.columns = [months[m - 1] for m in pivot.columns]
    fig = px.imshow(pivot, title="Close Approaches by Month & Year",
                    color_continuous_scale="Viridis", labels=dict(color="Count"),
                    aspect="auto")
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def chart_scatter_matrix(df, dist_unit):
    cols = [c for c in ["dist","v_rel","v_inf","h","risk_score"]
            if c in df.columns and df[c].notna().any()]
    color_col = "object_type" if "object_type" in df.columns else None
    if len(cols) < 2:
        st.info("Not enough numeric columns for a scatter matrix.")
        return
    labels = {
        "dist": f"Dist ({dist_unit})", "v_rel": "V_rel",
        "v_inf": "V∞", "h": "H mag", "risk_score": "Risk",
    }
    fig = px.scatter_matrix(
        df.dropna(subset=cols[:4]), dimensions=cols[:5], color=color_col,
        title="Multi-variable Scatter Matrix",
        labels=labels,
        color_discrete_sequence=["#6366f1", "#f59e0b"],
    )
    fig.update_traces(marker=dict(size=4, opacity=0.6))
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


def chart_top10_closest(df, dist_unit):
    top = df.nsmallest(10, "dist")[["des", "dist", "v_rel", "cd"]].copy()
    top["label"] = top["des"].str[:22]

    fig = px.bar(
        top, x="dist", y="label", orientation="h",
        title=f"Top 10 Closest Approaches ({dist_unit})",
        labels={"dist": f"Distance ({dist_unit})", "label": "Object"},
        color="v_rel", color_continuous_scale="Plasma",
    )
    # FIX: Override yaxis in a copy of BASE_LAYOUT to avoid "multiple values" error
    layout = dict(**BASE_LAYOUT)
    layout["yaxis"] = dict(autorange="reversed", gridcolor="#1e293b", linecolor="#1e293b")
    fig.update_layout(**layout)
    st.plotly_chart(fig, use_container_width=True)


def chart_cumulative_timeline(df, dist_unit):
    """NEW: Cumulative approach count over time."""
    df2 = df.sort_values("cd").copy()
    color_col = "object_type" if "object_type" in df2.columns else None

    if color_col:
        # Compute per-group cumulative count so each type has its own correct curve
        df2["cumcount"] = df2.groupby(color_col).cumcount() + 1
    else:
        df2["cumcount"] = range(1, len(df2) + 1)

    fig = px.line(df2, x="cd", y="cumcount", color=color_col,
                  title="Cumulative Close Approaches Over Time",
                  labels={"cd": "Date", "cumcount": "Cumulative Count"},
                  color_discrete_sequence=["#6366f1", "#06b6d4"])
    fig.update_layout(**BASE_LAYOUT)
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
#  METRICS BANNER
# ─────────────────────────────────────────────────────────────────────────────
def render_metrics(df, dist_unit):
    card = (f"background:{T['card']};border:1px solid {T['border']};"
            "border-radius:12px;padding:20px 24px;text-align:center;")
    closest  = df["dist"].min()
    fastest  = df["v_rel"].max()
    count    = len(df)

    # FIX: guard against empty or all-NaT cd column
    valid_cd = df["cd"].dropna()
    if not valid_cd.empty:
        soonest  = valid_cd.min()
        date_str = soonest.strftime("%b %d, %Y")
    else:
        date_str = "N/A"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div style="{card}"><div style="font-size:2rem">☄️</div>'
                    f'<div style="font-size:2rem;font-weight:700;color:{T["accent"]}">{count}</div>'
                    f'<div style="color:{T["sub"]};font-size:.85rem">Total Approaches</div></div>',
                    unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div style="{card}"><div style="font-size:2rem">📏</div>'
                    f'<div style="font-size:2rem;font-weight:700;color:{T["accent2"]}">{closest:.4f}</div>'
                    f'<div style="color:{T["sub"]};font-size:.85rem">Closest ({dist_unit})</div></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div style="{card}"><div style="font-size:2rem">⚡</div>'
                    f'<div style="font-size:2rem;font-weight:700;color:{T["accent3"]}">{fastest:.1f}</div>'
                    f'<div style="color:{T["sub"]};font-size:.85rem">Fastest (km/s)</div></div>',
                    unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div style="{card}"><div style="font-size:2rem">📅</div>'
                    f'<div style="font-size:1.3rem;font-weight:700;color:{T["ok"]}">{date_str}</div>'
                    f'<div style="color:{T["sub"]};font-size:.85rem">Earliest Date</div></div>',
                    unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  CSS & HEADER
# ─────────────────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
            background-color: {T['bg']};
            color: {T['text']};
        }}
        .stApp {{
            background: radial-gradient(ellipse at top, #0f172a 0%, {T['bg']} 70%);
        }}
        section[data-testid="stSidebar"] {{
            background-color: #0d1220;
            border-right: 1px solid {T['border']};
        }}
        section[data-testid="stSidebar"] * {{ color: {T['text']} !important; }}
        .stButton > button {{
            background: linear-gradient(135deg, {T['accent']}, {T['accent2']});
            color: white; border: none; border-radius: 10px;
            padding: .6rem 1.4rem; font-weight: 600; font-size: .95rem;
            transition: all .2s ease;
            box-shadow: 0 4px 15px rgba(99,102,241,.35);
            width: 100%;
        }}
        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(99,102,241,.5);
        }}
        .stDownloadButton > button {{
            background: linear-gradient(135deg,#10b981,#06b6d4);
            color: white; border: none; border-radius: 10px;
            padding: .6rem 1.4rem; font-weight: 600; width: 100%;
        }}
        div[data-testid="stDataFrame"] {{
            border-radius: 12px; border: 1px solid {T['border']}; overflow: hidden;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 6px; background: {T['card']}; padding: 6px;
            border-radius: 12px; border: 1px solid {T['border']};
            flex-wrap: wrap;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px; color: {T['sub']}; font-weight: 500;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg,{T['accent']},{T['accent2']}) !important;
            color: white !important;
        }}
        .block-container {{ padding-top: 2rem; padding-bottom: 2rem; }}
        div[data-testid="metric-container"] {{
            background: {T['card']}; border-radius: 12px;
            border: 1px solid {T['border']}; padding: 1rem;
        }}
    </style>
    """, unsafe_allow_html=True)


def render_header(unseen):
    # Badge is built separately and injected as its own div — never inside a <p> tag,
    # because Streamlit can surface a literal closing </p> as visible text.
    badge_html = ""
    if unseen:
        badge_html = (
            f'<div style="margin-top:.6rem;">'
            f'<span style="background:{T["danger"]};color:white;font-size:.75rem;'
            f'padding:3px 10px;border-radius:20px;">'
            f'{unseen} new alert{"s" if unseen != 1 else ""}'
            f'</span></div>'
        )
    accent2 = T['accent2']
    sub     = T['sub']
    header_html = (
        '<div style="text-align:center;padding:2rem 0 1.5rem;">'
        '<div style="font-size:3.5rem;margin-bottom:.5rem;">🌌</div>'
        '<h1 style="font-size:2.8rem;font-weight:800;'
        'background:linear-gradient(135deg,#6366f1,#06b6d4,#f59e0b);'
        '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
        'margin:0;line-height:1.1;">'
        'Asteroid &amp; Comet<br>Close Approach Explorer'
        '</h1>'
        f'<div style="color:{sub};font-size:1.05rem;margin-top:.75rem;'
        'max-width:640px;margin-left:auto;margin-right:auto;">'
        f'Real-time data from <strong style="color:{accent2};">NASA JPL CNEOS CAD API</strong>'
        ' &#8212; explore every known close flyby, predict future encounters,'
        ' assess risk, and set smart alerts.'
        '</div>'
        + badge_html +
        '</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="🌌 Close Approach Explorer",
        page_icon="☄️", layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()
    init_notifications()
    render_header(st.session_state.get("notif_unseen", 0))

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown(f'<div style="text-align:center;margin-bottom:1.2rem;">'
                    f'<span style="font-size:1.4rem;font-weight:700;color:{T["accent"]};">'
                    f'⚙️ Mission Parameters</span></div>', unsafe_allow_html=True)

        body_display = st.selectbox("🪐 Target Body", list(BODY_CODES.keys()), index=2)
        body_emoji   = BODY_EMOJIS.get(body_display, "🌑")
        body_code    = BODY_CODES[body_display]

        st.markdown("**📅 Date Window**")
        today    = datetime.today()
        date_min = st.date_input("Start Date", value=today,
                                 min_value=datetime(1900, 1, 1),
                                 max_value=datetime(2200, 12, 31))

        end_mode = st.radio("End Date", ["Days from Start", "Specific Date"], horizontal=True)
        if end_mode == "Days from Start":
            days         = st.slider("Days", 1, 3650, 365, 1)
            date_max_str = (datetime.combine(date_min, datetime.min.time())
                            + timedelta(days=days)).strftime("%Y-%m-%d")
        else:
            date_max_dt  = st.date_input("End Date",
                                         value=today + timedelta(days=365),
                                         min_value=date_min,
                                         max_value=datetime(2200, 12, 31))
            date_max_str = date_max_dt.strftime("%Y-%m-%d")

        st.markdown("**📏 Distance**")
        dist_unit = st.selectbox("Unit", ["AU", "LD"])
        dist_max  = st.text_input("Max Distance", "0.05" if dist_unit == "AU" else "20")

        st.markdown("**☄️ Object Filter**")
        object_type = st.selectbox("Type", ["NEO", "Comet", "Both"])
        limit       = st.slider("Max Records", 10, 1000, 500, 10)

        st.markdown("---")
        fetch_clicked = st.button(f"🚀 Launch Query — {body_emoji} {body_display}")

        # ── Sidebar stats (if data loaded) ───────────────────────────────────
        if "df" in st.session_state and not st.session_state["df"].empty:
            df_s = st.session_state["df"]
            st.markdown("---")
            st.markdown(f'<div style="color:{T["sub"]};font-size:.8rem;text-align:center;">'
                        f'📊 Loaded: <strong style="color:{T["text"]};">{len(df_s)}</strong> objects'
                        f'</div>', unsafe_allow_html=True)


    date_min_str = date_min.strftime("%Y-%m-%d")

    # ── Fetch ─────────────────────────────────────────────────────────────────
    if fetch_clicked:
        with st.spinner("🛰️ Communicating with NASA JPL…"):
            if object_type == "Both":
                df = fetch_combined(body_code, date_min_str, date_max_str,
                                    dist_max, dist_unit, limit)
            else:
                raw = fetch_close_approaches(body_code, date_min_str, date_max_str,
                                             dist_max, dist_unit, limit, object_type)
                df  = parse_data(raw, object_type)

        if not df.empty:
            scan_and_fire(df, dist_unit)

        st.session_state["df"]        = df
        st.session_state["body"]      = body_display
        st.session_state["dist_unit"] = dist_unit
        st.session_state["date_min"]  = date_min_str
        st.session_state["date_max"]  = date_max_str

        if df.empty:
            st.warning("⚠️ No close approaches found. Try wider date / distance parameters.")

    # ── Display ────────────────────────────────────────────────────────────
    if "df" in st.session_state and not st.session_state["df"].empty:
        df        = st.session_state["df"]
        body      = st.session_state["body"]
        dist_unit = st.session_state["dist_unit"]
        date_min_str = st.session_state.get("date_min", "")
        date_max_str = st.session_state.get("date_max", "")

        st.success(f"✅ **{len(df)}** close approaches near "
                   f"**{BODY_EMOJIS.get(body,'🌑')} {body}**")
        st.markdown("<br>", unsafe_allow_html=True)
        render_metrics(df, dist_unit)
        st.markdown("<br>", unsafe_allow_html=True)

        unseen = st.session_state.get("notif_unseen", 0)
        alert_tab_label = f"🔔 Alerts {'🔴' if unseen else ''}"

        tabs = st.tabs([
            "🔭 Scatter", "⚡ Velocity", "📏 Distance",
            "🗓️ Heatmap",  "🔀 Matrix",  "🏆 Top 10",
            "📈 Cumulative",
            alert_tab_label,
        ])
        (t_scatter, t_vel, t_dist, t_heat, t_matrix,
         t_top10, t_cumul, t_alerts) = tabs

        with t_scatter:
            add_trend = st.checkbox("✨ Add OLS Trendline (requires statsmodels)")
            chart_scatter(df, body, dist_unit, add_trend)

        with t_vel:
            chart_velocity_histogram(df)

        with t_dist:
            chart_distance_histogram(df, dist_unit)

        with t_heat:
            chart_monthly_heatmap(df)

        with t_matrix:
            chart_scatter_matrix(df, dist_unit)

        with t_top10:
            chart_top10_closest(df, dist_unit)

        with t_cumul:
            chart_cumulative_timeline(df, dist_unit)

        with t_alerts:
            render_notification_tab(dist_unit)

    elif "df" not in st.session_state:
        st.markdown(f"""
        <div style="background:{T['card']};border:1px solid {T['border']};border-radius:16px;
                    padding:3rem;text-align:center;margin:2rem auto;max-width:680px;">
            <div style="font-size:4rem;">🔭</div>
            <h2 style="color:{T['accent']};margin:1rem 0 .5rem;">Ready for Launch</h2>
            <p style="color:{T['sub']};font-size:1rem;line-height:1.7;">
                Set your mission parameters in the sidebar and click
                <strong style="color:white;">🚀 Launch Query</strong> to pull live flyby
                data from NASA's Jet Propulsion Laboratory.
            </p>
            <div style="margin-top:1.5rem;display:flex;justify-content:center;gap:2rem;flex-wrap:wrap;">
                <span style="color:{T['sub']};font-size:.85rem;">☄️ Asteroids</span>
                <span style="color:{T['sub']};font-size:.85rem;">🌠 Comets</span>
                <span style="color:{T['sub']};font-size:.85rem;">🌍 9 Bodies</span>
                <span style="color:{T['sub']};font-size:.85rem;">📊 11 Chart Types</span>
                <span style="color:{T['sub']};font-size:.85rem;">🔮 Predictive Analytics</span>
                <span style="color:{T['sub']};font-size:.85rem;">⚠️ Risk Scoring</span>
                <span style="color:{T['sub']};font-size:.85rem;">🔔 Smart Alerts</span>
                <span style="color:{T['sub']};font-size:.85rem;">🪐 Multi-Body Compare</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        # Multi-body comparison always available
        st.markdown("### 🪐 Multi-Body Comparison")
        render_comparison_tab(dist_unit if "dist_unit" in st.session_state else "AU")

        st.markdown("---")
        st.markdown("#### 🔔 Pre-configure Alert Rules")
        render_notification_tab(dist_unit if "dist_unit" in st.session_state else "AU")

    else:
        # Data loaded but empty → show comparison & alerts
        st.markdown("### 🪐 Multi-Body Comparison")
        render_comparison_tab(st.session_state.get("dist_unit", "AU"))

    # Multi-body comparison always accessible via expander when data is loaded
    if "df" in st.session_state and not st.session_state["df"].empty:
        with st.expander("🪐 Multi-Body Comparison (always available)", expanded=False):
            render_comparison_tab(st.session_state.get("dist_unit", "AU"))

    st.markdown(f"""
    <div style="text-align:center;padding:2rem 0 1rem;color:{T['sub']};font-size:.82rem;
                border-top:1px solid {T['border']};margin-top:3rem;">
        🛰️ Data: <strong style="color:{T['accent2']};">NASA JPL CNEOS CAD API</strong>
        &nbsp;·&nbsp; Predictions: polynomial regression (numpy)
        &nbsp;·&nbsp; Risk: composite proximity/velocity/size metric
        &nbsp;·&nbsp; Alerts: in-app notification engine
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as _err:
        import traceback, sys
        st.error(
            "🚨 An unexpected error occurred. Please refresh the page or adjust your "
            "parameters and try again."
        )
        print(traceback.format_exc(), file=sys.stderr)