"""
app.py — the Growth Center screen (Streamlit).  Run:  streamlit run app.py

Tabs:
  Overview   – measure: funnel, targets vs actuals, spend vs budget, projection
  Campaigns  – diagnose: per-campaign scorecard, flags, bottlenecks, trends
  Decisions  – decide: recommendations + editable budget plan with projected outcome
  Execution  – manage: tasks, owners, deadlines; edit raw data; upload / reset dataset
  Copilot    – AI analyst that answers from the live database and proposes actions
"""

import os
from datetime import date
import pandas as pd
import streamlit as st

import db
import metrics
import copilot

st.set_page_config(page_title="CampusFest Growth Center", page_icon="🎪", layout="wide")
db.ensure_database()
t = metrics.load_all()          # read fresh every time the page reruns -> edits show up instantly

# ---------------- Sidebar: date + AI settings ----------------
event = t["event"].iloc[0]
st.sidebar.title("🎪 Growth Center")
st.sidebar.caption(f"{event.event_name} · event {event.event_starts_at:%d %b %Y}")
as_of = st.sidebar.date_input("Snapshot date (end of day)", value=event.history_end.date(),
                              min_value=event.history_start.date(), max_value=event.history_end.date())
as_of = str(as_of)
st.sidebar.caption("Every number shows only what was known at the end of this day.")


def secret(name, default=""):
    """Read a setting from Streamlit secrets or environment variables."""
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except Exception:
        return os.getenv(name, default)


PRESETS = {   # provider -> (base_url, example model). Model names change; check the provider's docs.
    "Gemini (free key)": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "OpenAI": ("", "gpt-4.1-mini"),
}
with st.sidebar.expander("🤖 AI settings"):
    provider = st.selectbox("Provider", list(PRESETS))
    base_url = st.text_input("Base URL", secret("LLM_BASE_URL", PRESETS[provider][0]))
    model = st.text_input("Model", secret("LLM_MODEL", PRESETS[provider][1]))
    api_key = st.text_input("API key", secret("LLM_API_KEY"), type="password")


def inr(x):
    return "—" if x is None or pd.isna(x) else f"₹{x:,.0f}"


def pct(x):
    return "—" if x is None or pd.isna(x) else f"{x:.0%}"


tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🔍 Campaigns", "🧭 Decisions", "✅ Execution", "🤖 Copilot"])

# =============================== 1. OVERVIEW ===============================
with tab1:
    o = metrics.overview(t, as_of)
    st.subheader(f"Where we stand on {as_of}  ·  targets: {o['target_version']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Identified people", f"{o['identified_external_people']:,}",
              f"{o['identified_external_people'] / o['identified_goal']:.0%} of goal {o['identified_goal']:,}", delta_color="off")
    c2.metric("Registered", f"{o['registered_external_people']:,}",
              f"{o['registered_external_people'] / o['registration_goal']:.0%} of goal {o['registration_goal']:,}", delta_color="off")
    c3.metric("Verified visitors", f"{o['verified_unique_visitors']:,}",
              f"{o['verified_unique_visitors'] / o['visitor_goal']:.0%} of goal {o['visitor_goal']:,}", delta_color="off")
    c4.metric("Spend", inr(o["marketing_spend_inr"]),
              f"{o['budget_used_pct']:.0%} of budget {inr(o['marketing_budget_inr'])}", delta_color="off")

    left, right = st.columns(2)
    with left:
        st.markdown("**Funnel**")
        f = metrics.funnel(t, as_of)
        st.bar_chart(f.set_index("stage"), horizontal=True)
        f["conversion from previous step"] = (f.people / f.people.shift(1)).map(pct)
        st.dataframe(f, hide_index=True, width="stretch")
    with right:
        st.markdown("**Registrations vs straight-line pace to goal**")
        st.line_chart(metrics.daily_registrations(t, as_of))
        status = ", ".join(f"{k}: {v:,}" for k, v in o["registration_status"].items())
        st.caption(f"Latest registration status — {status}")

    st.markdown("**Projection**")
    if o["event_has_started"]:
        st.info(f"Event has happened: {o['verified_unique_visitors']:,} verified unique visitors "
                f"({o['of_which_walk_ins_without_registration']} walk-ins without registration). "
                f"Show rate of registrants: {pct(o['show_rate_used'])}.")
    else:
        gap = o["projected_registrations_at_event"] - o["registration_goal"]
        st.info(f"At the last 7 days' speed ({o['registrations_per_day_last_7d']}/day) we reach "
                f"**{o['projected_registrations_at_event']:,} registrations** by the event "
                f"({gap:+,} vs goal) and about **{o['projected_visitors']:,} visitors** "
                f"(assumes show rate {pct(o['show_rate_used'])} — an assumption, no check-ins yet).")

# =============================== 2. CAMPAIGNS ===============================
with tab2:
    sc = metrics.campaign_scorecard(t, as_of)
    st.subheader("Campaign scorecard")
    st.caption("Flag rules: see metrics.RULES. ‘Scale’ = cheap and people commit; ‘Stop’ = too expensive or people don’t show.")
    view = sc[["campaign_name", "owner_name", "flag", "bottleneck", "marketing_spend_inr", "identified",
               "registrations", "confirmed", "visitors", "reg_rate", "confirm_rate", "show_rate",
               "brochure_rate", "opt_out_rate", "cost_per_registration", "cost_per_visitor"]].copy()
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        "marketing_spend_inr": st.column_config.NumberColumn("spend", format="₹%d"),
        "cost_per_registration": st.column_config.NumberColumn("₹/registration", format="₹%.0f"),
        "cost_per_visitor": st.column_config.NumberColumn("₹/visitor", format="₹%.0f"),
        **{c: st.column_config.NumberColumn(c, format="percent") for c in
           ["reg_rate", "confirm_rate", "show_rate", "brochure_rate", "opt_out_rate"]}})

    a, b = st.columns(2)
    with a:
        st.markdown("**Cost per registration (₹)** — lower is better")
        st.bar_chart(sc.set_index("campaign_name")["cost_per_registration"], horizontal=True)
    with b:
        if sc["cost_per_visitor"].notna().any():
            st.markdown("**Cost per verified visitor (₹)** — lower is better")
            st.bar_chart(sc.set_index("campaign_name")["cost_per_visitor"], horizontal=True)
        else:
            st.markdown("**Confirm rate** — before the event this is the best early signal")
            st.bar_chart(sc.set_index("campaign_name")["confirm_rate"], horizontal=True)

    st.markdown("**Drill into one campaign**")
    pick = st.selectbox("Campaign", sc.campaign_name)
    d1, d2 = st.columns(2)
    d1.line_chart(metrics.daily_registrations(t, as_of, pick))
    daily = metrics.daily_marketing(t, as_of, pick)
    d2.bar_chart(daily["marketing_spend_inr"])
    st.caption("Left: cumulative registrations. Right: daily spend (₹). Negative spend = vendor credit.")

# =============================== 3. DECISIONS ===============================
with tab3:
    st.subheader("What should we do?")
    for r in metrics.recommendations(t, as_of):
        st.markdown(f"- {r}")

    st.markdown("---\n**Next-edition budget plan** — edit budgets or status, then save. "
                "Projection = budget ÷ cost per person × registration rate × show rate (from the snapshot date).")
    plan = db.read_table("campaign_plan")
    edited = st.data_editor(plan, hide_index=True, width="stretch", key="plan_editor",
                            disabled=["campaign_name"], column_config={
                                "status": st.column_config.SelectboxColumn(options=["active", "paused", "stopped"]),
                                "planned_budget_inr": st.column_config.NumberColumn("planned budget ₹", min_value=0, step=1000)})
    if st.button("💾 Save plan"):
        db.save_app_table("campaign_plan", edited)
        st.success("Plan saved.")
        st.rerun()

    proj = metrics.plan_projection(t, as_of)
    st.dataframe(proj, hide_index=True, width="stretch")
    total_b, total_v = proj.planned_budget_inr.sum(), proj.projected_visitors.fillna(0).sum()
    goal = metrics.overview(t, as_of)["visitor_goal"]
    st.info(f"Plan total {inr(total_b)} → about **{total_v:,.0f} visitors from registrants** "
            f"(+ walk-ins). Current visitor goal: {goal:,}. Cost per projected visitor: {inr(total_b / total_v if total_v else None)}.")

# =============================== 4. EXECUTION ===============================
with tab4:
    st.subheader("Tasks")
    tasks = db.read_table("tasks")
    open_tasks = tasks[tasks.status != "done"]
    overdue = open_tasks[pd.to_datetime(open_tasks.due_date, errors="coerce") < pd.Timestamp(date.today())]
    m1, m2, m3 = st.columns(3)
    m1.metric("Open tasks", len(open_tasks))
    m2.metric("Overdue", len(overdue))
    m3.metric("Done", int((tasks.status == "done").sum()))

    edited_tasks = st.data_editor(tasks, num_rows="dynamic", hide_index=True, width="stretch",
                                  key="task_editor", disabled=["id", "created_at"], column_config={
                                      "status": st.column_config.SelectboxColumn(options=["todo", "doing", "done"]),
                                      "campaign_name": st.column_config.SelectboxColumn(options=list(t["campaigns"].campaign_name)),
                                  })
    if st.button("💾 Save tasks"):
        edited_tasks["created_at"] = edited_tasks["created_at"].fillna(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"))
        edited_tasks["created_by"] = edited_tasks["created_by"].fillna("user")
        db.save_app_table("tasks", edited_tasks)
        st.success("Tasks saved.")
        st.rerun()

    with st.expander("✏️ Edit campaign data (changes update every chart and the Copilot)"):
        dm = db.read_table("daily_marketing")
        pick = st.selectbox("Campaign to edit", ["(all)"] + list(t["campaigns"].campaign_name), key="dm_pick")
        shown = dm if pick == "(all)" else dm[dm.campaign_name == pick]
        edited_dm = st.data_editor(shown, num_rows="dynamic", hide_index=True, width="stretch", key="dm_editor")
        if st.button("💾 Save campaign data"):
            rest = dm if pick == "(all)" else dm[dm.campaign_name != pick]
            db.replace_table("daily_marketing", pd.concat([rest, edited_dm]) if pick != "(all)" else edited_dm)
            st.success("Saved.")
            st.rerun()

    with st.expander("📥 Load a new dataset / reset"):
        up = st.file_uploader("Upload an Excel file with the same sheets", type=["xlsx"])
        if up and st.button("Load uploaded file"):
            st.write(db.load_excel(up))
            st.rerun()
        if st.button("↩️ Reset to original dataset (clears plan and tasks)"):
            st.write(db.reset_to_original())
            st.rerun()

# =============================== 5. COPILOT ===============================
with tab5:
    st.subheader("AI Growth Analyst")
    st.caption(f"Answers from the live database as of **{as_of}**. Try: “Which campaign has the worst show rate and what should we do?”, "
               "“How did paid social compare with referrals on cost per visitor?”, “What is the average age of attendees?”")
    if "chat" not in st.session_state:
        st.session_state.chat = []        # [{'role','content','tools'}]
    if "pending" not in st.session_state:
        st.session_state.pending = []     # actions proposed by the AI, waiting for Confirm

    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tools"):
                with st.expander(f"🔧 Data used ({len(m['tools'])} tool calls)"):
                    for call in m["tools"]:
                        st.markdown(f"`{call['tool']}` {call['args']}")
                        st.json(call["result"], expanded=False)

    # Actions waiting for the user's OK
    for i, p in enumerate(list(st.session_state.pending)):
        with st.container(border=True):
            if p["type"] == "task":
                st.markdown(f"**Proposed task:** {p['title']} · campaign: {p.get('campaign_name')} · "
                            f"owner: {p.get('owner')} · due: {p.get('due_date')}  \n_Why: {p.get('reason')}_")
            else:
                st.markdown(f"**Proposed plan change:** {p['campaign_name']} → budget {p.get('new_budget_inr')}, "
                            f"status {p.get('new_status')}  \n_Why: {p.get('reason')}_")
            ok, no = st.columns(2)
            if ok.button("✅ Confirm", key=f"ok{i}"):
                if p["type"] == "task":
                    db.add_task(p["title"], p.get("campaign_name"), p.get("owner"), p.get("due_date"), created_by="copilot")
                else:
                    db.update_plan(p["campaign_name"], p.get("new_budget_inr"), p.get("new_status"))
                st.session_state.pending.pop(i)
                st.rerun()
            if no.button("✖️ Discard", key=f"no{i}"):
                st.session_state.pending.pop(i)
                st.rerun()

    question = st.chat_input("Ask about campaigns, funnel, budget, tasks…")
    if question:
        if not api_key:
            st.error("Add an API key in the sidebar (🤖 AI settings) first.")
        else:
            history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[-10:]]
            st.session_state.chat.append({"role": "user", "content": question})
            with st.spinner("Analysing live data…"):
                try:
                    answer, used = copilot.ask(question, history, as_of, st.session_state.pending,
                                               api_key=api_key, model=model, base_url=base_url)
                except Exception as e:
                    answer, used = f"⚠️ The AI call failed: {e}", []
            st.session_state.chat.append({"role": "assistant", "content": answer, "tools": used})
            st.rerun()
