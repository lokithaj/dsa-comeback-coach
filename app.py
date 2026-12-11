"""
DSA Comeback Coach - Streamlit dashboard.

Run:  streamlit run app.py
"""
import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.common import DEMO_LOG, LC_LOG, LOG_COLUMNS, MODELS, load_log, load_problems, load_topics
from src.leetcode import RAW_SUBMISSIONS, LeetCodeError, sync
from src.evaluate import fit_full, run_evaluation
from src.features import FEATURE_NAMES, build_dataset
from src.hlr import HalfLifeRegression
from src.recommend import comeback_plan, detect_breaks, practice_again, recall_curve, topic_states

st.set_page_config(page_title="DSA Comeback Coach", page_icon="🧠", layout="wide")
STATUS_COLORS = {"Strong": "#2a9d8f", "Fading": "#e9c46a", "Forgotten": "#e76f51", "Not started": "#adb5bd"}
MIN_REVIEWS_TO_TRAIN = 40

topics = load_topics()
problems = load_problems()
name_of = {k: v["name"] for k, v in topics.items()}


# ---------------------------------------------------------------- data + model
@st.cache_data(show_spinner=False)
def get_model_and_report(log_csv: str):
    log = pd.read_csv(pd.io.common.StringIO(log_csv), parse_dates=["date"])
    n = len(build_dataset(log, topics))
    if n < MIN_REVIEWS_TO_TRAIN:
        # too little personal data: fall back to the model trained on the demo learner
        return HalfLifeRegression.load(MODELS / "hlr.json").to_dict(), None, n
    report = run_evaluation(log, topics) if n >= 60 else None
    return fit_full(log, topics).to_dict(), report, n


def model_from_dict(d):
    m = HalfLifeRegression(l2=d["l2"], guess=d["guess"], slip=d["slip"])
    m.theta = np.array(d["theta"])
    return m


COOKIE_HELP = """
1. Log in to **leetcode.com** in Chrome / Edge
2. Press **F12** → **Application** tab (Firefox: **Storage**)
3. **Cookies → https://leetcode.com**
4. Copy the value of **LEETCODE_SESSION**

It's only used for this sync and is never saved to disk. Treat it like a password:
don't paste it anywhere else. It expires after a few weeks; just copy a fresh one.
"""


def leetcode_panel():
    raw = json.loads(RAW_SUBMISSIONS.read_text()) if RAW_SUBMISSIONS.exists() else {}
    user = st.text_input("LeetCode username", value=raw.get("username") or "")
    cookie = st.text_input("Session cookie (for full history)", type="password",
                           help="Without it LeetCode only shares your last 20 accepted solutions.")
    with st.expander("How do I get the cookie?"):
        st.markdown(COOKIE_HELP)
    if st.button("🔄 Sync with LeetCode", type="primary", disabled=not user, width="stretch"):
        with st.status("Syncing…", expanded=True) as box:
            try:
                summary = sync(user.strip(), cookie or None, progress=box.write)
                box.update(label=f"Synced {summary['attempts']} attempts", state="complete")
                if summary["unmapped"]:
                    st.caption(f"{len(summary['unmapped'])} problems are in topics this app doesn't track "
                               "yet (math, bit manipulation…) and were skipped.")
                st.cache_data.clear()
            except LeetCodeError as e:
                box.update(label="Sync failed", state="error")
                st.error(str(e))
    if raw:
        st.caption(f"Last sync: **{raw['username']}**, {len(raw['submissions'])} submissions stored")
        if not raw.get("full_history"):
            st.warning("Only recent accepted solutions (no cookie). Add your session cookie to get your "
                       "full history, including wrong attempts, which the model needs.")


with st.sidebar:
    st.title("🧠 DSA Comeback Coach")
    source = st.radio("Data source", ["LeetCode", "Demo learner (simulated)"],
                      help="Demo data is a simulated student with exam breaks, useful to explore the app.")
    if source == "LeetCode":
        leetcode_panel()
        log_path = LC_LOG
    else:
        log_path = DEMO_LOG
    if not log_path.exists():
        pd.DataFrame(columns=LOG_COLUMNS).to_csv(log_path, index=False)

    log = load_log(log_path)
    is_demo = source.startswith("Demo")
    st.divider()
    if is_demo:
        base = log.date.max()
        st.subheader("⏩ Simulate a break")
        gap = st.slider("Days away from DSA", 0, 90, 21)
    else:
        base = dt.datetime.now()
        st.subheader("⏩ Look ahead")
        gap = st.slider("What if I take a break of… (days from today)", 0, 90, 0)
    now = (base + dt.timedelta(days=gap)).replace(second=0, microsecond=0)
    last = log.date.max() if len(log) else None
    st.caption(f"Analysing as of **{now:%d %b %Y}**" +
               (f" · last practice {last:%d %b %Y} ({(now - last).days} days before)" if last is not None else ""))

if source == "LeetCode" and log.empty:
    st.title("Connect your LeetCode")
    st.write("Enter your username in the sidebar and press **Sync**. Add your session cookie to import your "
             "full submission history: every accepted *and* wrong attempt, with timestamps. The app then works "
             "out which topics you've forgotten and which problems you should solve again.")
    st.info("Want to explore first? Pick **Demo learner** in the sidebar.")
    st.stop()

model_dict, report, n_reviews = get_model_and_report(log.to_csv(index=False))
model = model_from_dict(model_dict)
states = topic_states(log, topics, model, now)
practised = states.dropna(subset=["recall"])

tab_overview, tab_plan, tab_activity, tab_diag, tab_curves, tab_model, tab_log = st.tabs(
    ["📊 Recall overview", "🔁 Comeback plan", "🗓️ Activity & breaks", "🧪 Diagnostic", "📈 Forgetting curves",
     "🧠 Model", "📜 History"])

# ---------------------------------------------------------------- overview
with tab_overview:
    if practised.empty:
        st.info("No practice found yet. Solve some problems on LeetCode and press **Sync**.")
    else:
        c = st.columns(4)
        c[0].metric("Topics practised", f"{len(practised)} / {len(topics)}")
        c[1].metric("Average recall", f"{practised.recall.mean():.0%}")
        c[2].metric("Fading", int((practised.status == "Fading").sum()))
        c[3].metric("Forgotten", int((practised.status == "Forgotten").sum()))

        df = states.copy()
        df["recall_pct"] = (df.recall.fillna(0) * 100).round()
        fig = px.bar(df, x="recall_pct", y="name", color="status", orientation="h",
                     color_discrete_map=STATUS_COLORS, category_orders={"name": list(name_of.values())},
                     labels={"recall_pct": "Predicted chance of solving cleanly today (%)", "name": ""},
                     hover_data={"attempts": True, "days_since": ":.0f", "half_life": ":.1f", "status": True})
        fig.update_layout(height=620, xaxis_range=[0, 100], legend_title_text="", margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")

        tbl = practised[["name", "status", "attempts", "days_since", "half_life", "recall", "review_due"]].copy()
        tbl.columns = ["Topic", "Status", "Attempts", "Days since", "Half-life (days)", "Recall", "Review due"]
        tbl["Recall"] = (tbl["Recall"] * 100).round().astype(int).astype(str) + "%"
        tbl["Review due"] = tbl["Review due"].dt.strftime("%d %b %Y")
        st.dataframe(tbl.round(1), hide_index=True, width="stretch")

# ---------------------------------------------------------------- plan
with tab_plan:
    st.subheader(f"Today's comeback session · {now:%d %b %Y}")
    k = st.slider("How many problems today?", 2, 8, 4)
    plan = comeback_plan(states, topics, problems, log, now, k=k)
    if plan.empty:
        st.success("Nothing has faded below the review line. Keep learning new topics! 🎉")
    else:
        st.caption("Ordered so that foundations come first: if a prerequisite has faded, you fix it before the topic built on it.")
        for _, r in plan.iterrows():
            with st.container(border=True):
                a, b = st.columns([3, 1])
                a.markdown(f"**{r.step}. {r['name']}** · predicted recall **{r.recall:.0%}**  \n"
                           f"↳ {r.why}  \n"
                           f"📝 [{r.problem}]({r.url}) · *{r.difficulty}* · {r.kind}")
                b.progress(float(r.recall))
        st.session_state["plan_topics"] = list(plan.topic)

    st.divider()
    st.subheader("🔁 Problems to practise again")
    st.caption("Problems you've solved before, in topics that have faded. Re-solving them without looking at "
               "your old code is the fastest way to bring a topic back. Ones you struggled with come first.")
    again = practice_again(log, states, problems, now)
    if again.empty:
        st.write("Nothing to re-solve: every topic you've practised is still above the review line.")
    else:
        view = again[["problem", "url", "topic", "difficulty", "why"]].copy()
        view["topic"] = view.topic.map(name_of)
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "url": st.column_config.LinkColumn("Link", display_text="open ↗"),
            "problem": "Problem", "topic": "Topic", "difficulty": "Level", "why": "Why"})

# ---------------------------------------------------------------- activity
with tab_activity:
    hist = log[log.date <= now]
    if hist.empty:
        st.info("No practice yet.")
    else:
        daily = (hist.assign(day=hist.date.dt.normalize(),
                             result=np.where(hist.solved == 1, "Solved", "Not solved"))
                 .groupby(["day", "result"]).size().reset_index(name="problems"))
        fig = px.bar(daily, x="day", y="problems", color="result",
                     color_discrete_map={"Solved": "#2a9d8f", "Not solved": "#e76f51"},
                     labels={"day": "", "problems": "Problems attempted", "result": ""})
        breaks = detect_breaks(log, now)
        for _, b in breaks.iterrows():
            fig.add_vrect(x0=b["from"], x1=b["to"] + pd.Timedelta(days=1), fillcolor="gray", opacity=0.12,
                          line_width=0, annotation_text=f"{b['days']}d break", annotation_position="top left")
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=20, b=0), legend=dict(orientation="h", y=1.12))
        st.plotly_chart(fig, width="stretch")

        st.subheader("What each break cost you")
        if breaks.empty:
            st.write("No breaks of 7+ days found. Nice consistency!")
        else:
            rows = []
            for _, b in breaks.iterrows():
                start = b["from"].to_pydatetime()
                end = (b["to"] + pd.Timedelta(days=1)).to_pydatetime()
                before = topic_states(log, topics, model, start).dropna(subset=["recall"])
                after = topic_states(log, topics, model, end).dropna(subset=["recall"])
                if before.empty:
                    continue
                drop = (before.set_index("topic").recall - after.set_index("topic").recall).sort_values(ascending=False)
                rows.append({"Break": f"{b['from']:%d %b} → {b['to']:%d %b %Y}", "Days": b["days"],
                             "Avg recall before": f"{before.recall.mean():.0%}",
                             "Avg recall after": f"{after.recall.mean():.0%}",
                             "Hit hardest": ", ".join(name_of[t] for t in drop.index[:3])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.caption("Topics with short half-lives (few clean solves, recent failures) lose the most during a break. "
                       "Reviewing them once right before exams start is the cheapest protection.")

        st.subheader("Practice by topic")
        cnt = hist.groupby("topic").agg(attempts=("problem", "size"), solved=("solved", "sum")).reindex(list(topics)).fillna(0)
        cnt["topic"] = cnt.index.map(name_of)
        fig2 = px.bar(cnt, x="topic", y="solved", labels={"solved": "Problems solved", "topic": ""},
                      color_discrete_sequence=["#2a9d8f"])
        fig2.update_layout(height=320, showlegend=False, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig2, width="stretch")

# ---------------------------------------------------------------- diagnostic
with tab_diag:
    st.subheader("Feels familiar ≠ actually remembered")
    st.write("Before solving, rate how confident you feel. After solving, record what really happened. "
             "The gap between the two shows you where you're overconfident.")
    default = st.session_state.get("plan_topics", list(practised.sort_values("recall").topic[:4]))
    picked = st.multiselect("Topics to test", list(topics), default=default, format_func=name_of.get)
    outcome_opts = ["Solved cleanly", "Solved with hints", "Couldn't solve"]
    answers = []
    for t in picked:
        c1, c2, c3 = st.columns([2, 2, 2])
        c1.markdown(f"**{name_of[t]}**")
        conf = c2.select_slider("Confidence", [1, 2, 3, 4, 5], value=3, key=f"conf_{t}",
                                format_func=lambda v: {1: "1 · no idea", 3: "3 · maybe", 5: "5 · easy"}.get(v, str(v)))
        res = c3.radio("Result", outcome_opts, key=f"res_{t}", horizontal=True)
        answers.append((t, conf, res))

    if picked and st.button("Analyse my calibration", type="primary"):
        st_idx = states.set_index("topic")
        rows = []
        for t, conf, res in answers:
            felt = (conf - 1) / 4
            actual = 1.0 if res == outcome_opts[0] else 0.5 if res == outcome_opts[1] else 0.0
            pred = st_idx.at[t, "recall"]
            flag = ("⚠️ Overconfident" if felt - actual >= 0.5 else
                    "💡 Underconfident" if actual - felt >= 0.5 else "✅ Well calibrated")
            rows.append({"Topic": name_of[t], "You felt": f"{felt:.0%}",
                         "Model predicted": "-" if pd.isna(pred) else f"{pred:.0%}",
                         "Actual": res, "Verdict": flag})
        out = pd.DataFrame(rows)
        st.dataframe(out, hide_index=True, width="stretch")
        over = out[out.Verdict.str.startswith("⚠️")]
        if len(over):
            st.warning("The **illusion of familiarity** is strongest on: " + ", ".join(over.Topic) +
                       ". Revise these first, even though they feel fine.")


# ---------------------------------------------------------------- curves
with tab_curves:
    st.subheader("How your memory of each topic decays and recovers")
    opts = list(practised.topic)
    if not opts:
        st.info("Log some practice first.")
    else:
        sel = st.multiselect("Topics", opts, default=opts[:3], format_func=name_of.get)
        fig = go.Figure()
        palette = px.colors.qualitative.Set2
        for i, t in enumerate(sel):
            curve, hist = recall_curve(log, topics, model, t, now)
            color = palette[i % len(palette)]
            fig.add_trace(go.Scatter(x=curve.date, y=curve.recall * 100, mode="lines", name=name_of[t],
                                     line=dict(color=color, width=2)))
            ok = (hist.solved == 1) & (hist.hints == 0)
            for mask, sym, label in [(ok, "circle", "clean"), (~ok, "x", "failed / hints")]:
                fig.add_trace(go.Scatter(
                    x=hist.date[mask], y=[100 if label == "clean" else 4] * int(mask.sum()), mode="markers",
                    marker=dict(symbol=sym, size=9, color=color), name=f"{name_of[t]} · {label}",
                    text=hist.problem[mask], hovertemplate="%{text}<br>%{x|%d %b}<extra></extra>",
                    showlegend=False))
        fig.add_vline(x=now, line_dash="dot", line_color="gray")
        fig.add_hline(y=80, line_dash="dash", line_color="lightgray", annotation_text="review line")
        fig.update_layout(height=480, yaxis_title="Predicted recall (%)", yaxis_range=[0, 105],
                          margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        st.caption("● = solved cleanly, ✕ = failed or needed hints. After each clean solve the curve resets "
                   "and decays more slowly (longer half-life). The long slides are your breaks.")

# ---------------------------------------------------------------- model
with tab_model:
    st.subheader("Half-Life Regression")
    st.latex(r"h = 2^{\theta \cdot x} \qquad p(\text{recall}) = g + (1-g-s)\cdot 2^{-\Delta / h}")
    st.write(f"**Δ** = days since last practice, **h** = memory half-life, **g / s** = guess / slip "
             f"({model.guess:.2f} / {model.slip:.2f}). Trained on **{n_reviews}** reviews from this log.")
    if n_reviews < MIN_REVIEWS_TO_TRAIN:
        st.info(f"Your log has fewer than {MIN_REVIEWS_TO_TRAIN} reviews, so the app is using the model "
                "trained on the demo learner as a starting point. It switches to your own model automatically.")
    w = pd.DataFrame({"feature": FEATURE_NAMES, "weight": model.theta})
    w["effect on half-life"] = [f"× {2 ** v:.2f}" for v in w.weight]
    w.loc[0, "effect on half-life"] = f"base = {2 ** w.weight[0]:.1f} days"
    st.dataframe(w.round(3), hide_index=True, width="stretch")

    rep = report
    if rep is None and source.startswith("Demo") and (MODELS / "metrics.json").exists():
        rep = json.loads((MODELS / "metrics.json").read_text())
    if rep:
        st.markdown(f"#### Does it beat the baselines?  \nTrained on the past, tested on the future "
                    f"({rep['n_test']} reviews from {rep['test_from']} on).")
        res = pd.DataFrame(rep["results"]).set_index("model").round(3)
        st.dataframe(res.style.highlight_max("AUC", color="#d8f3dc")
                     .highlight_min(["Log-loss", "Brier"], color="#d8f3dc"), width="stretch")
        st.caption("AUC: higher is better (ranks remembered vs forgotten). Log-loss and Brier: lower is better "
                   "(are the probabilities honest?).")
        rel = pd.DataFrame(rep["reliability"])
        fig = go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"),
                                    name="perfect"),
                         go.Scatter(x=rel.predicted, y=rel.actual, mode="markers+lines", name="HLR",
                                    marker=dict(size=8 + rel["count"] / rel["count"].max() * 14),
                                    text=rel["count"], hovertemplate="n=%{text}<extra></extra>")])
        fig.update_layout(height=380, xaxis_title="Predicted recall", yaxis_title="Actual clean-solve rate",
                          margin=dict(l=0, r=0, t=30, b=0), title="Calibration on the test period")
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("Log at least 60 reviews to see a proper train/test evaluation on your own data.")

# ---------------------------------------------------------------- history
with tab_log:
    st.subheader("Practice history")
    if source == "LeetCode":
        st.caption("Imported from LeetCode: one row per problem per day. Solve more problems there and press "
                   "**Sync** to update.")
    else:
        st.caption("Simulated learner used for the demo.")
    cols = [c for c in ["date", "topic", "problem", "difficulty", "solved", "wrong_submissions", "time_min"]
            if c in log.columns]
    view = log.sort_values("date", ascending=False)[cols].copy()
    view["topic"] = view.topic.map(name_of)
    st.dataframe(view, hide_index=True, width="stretch")
