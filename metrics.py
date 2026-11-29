"""
metrics.py — every NUMBER in the app is calculated here (dashboard AND chatbot use it).

Key rules from the dataset's read-me (this is what makes the numbers correct):
  1. Duplicate rows with the same ID are removed when loading (see db.py).
  2. "As of date D" means the END of day D (23:59:59 IST). Nothing after it may be counted.
  3. A registration's status = its LATEST history version on or before D.
  4. Only person_type == 'external' counts toward attendee goals.
  5. A real visitor = check-in with result 'admitted' AND verification 'verified'.
     Count unique people, not check-in rows (one person can enter on both days).
  6. Targets change over time: use the latest target version effective on or before D.
"""

import pandas as pd
from db import read_table

# ---- Assumptions (clearly NOT from data). Change them here. ----
SHOW_RATE_ASSUMPTION = 0.69   # used only before the event, when no check-ins exist (2025 actual was 0.69)
DECAY = 1.5                   # in the plan model, spend above what was observed costs 1.5x per person

# ---- Scale / Change / Stop rules (same thresholds as slide 3) ----
RULES = {
    "after_event": {"scale_max_cost_per_visitor": 100, "scale_min_show_rate": 0.75,
                    "stop_min_cost_per_visitor": 250, "stop_max_show_rate": 0.55},
    "before_event": {"scale_max_cost_per_reg": 70, "scale_min_confirm_rate": 0.85,
                     "stop_min_cost_per_reg": 150, "stop_max_opt_out_rate": 0.10},
    "min_registrations_to_judge": 20,
}


def load_all():
    """Read all tables from SQLite and turn date text into real dates."""
    t = {name: read_table(name) for name in
         ["event", "targets", "campaigns", "daily_marketing", "people", "interactions",
          "registrations", "registration_history", "checkins", "campaign_plan", "tasks"]}
    date_cols = {"targets": "effective_at", "daily_marketing": "activity_date", "people": "first_seen_at",
                 "interactions": "occurred_at", "registrations": "registered_at",
                 "registration_history": "effective_at", "checkins": "occurred_at"}
    for table, col in date_cols.items():
        t[table][col] = pd.to_datetime(t[table][col])
    for col in ["event_starts_at", "event_ends_at", "history_start", "history_end"]:
        t["event"][col] = pd.to_datetime(t["event"][col])
    return t


def end_of_day(as_of):
    return pd.Timestamp(as_of).normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)


def safe_div(a, b):
    return round(a / b, 4) if b else None


def snapshot(t, as_of):
    """Filter every table to what was known at the end of `as_of`. Returns a dict of DataFrames."""
    cut = end_of_day(as_of)
    external_ids = set(t["people"].loc[t["people"].person_type == "external", "person_id"])

    people = t["people"][(t["people"].first_seen_at <= cut) & t["people"].person_id.isin(external_ids)]
    regs = t["registrations"][(t["registrations"].registered_at <= cut) &
                              t["registrations"].person_id.isin(external_ids)]

    hist = t["registration_history"][t["registration_history"].effective_at <= cut]
    latest = hist.sort_values("effective_at").groupby("registration_id").tail(1)[["registration_id", "status"]]
    regs = regs.merge(latest, on="registration_id", how="left")
    regs["status"] = regs["status"].fillna("interested")

    ci = t["checkins"][t["checkins"].occurred_at <= cut]
    verified = ci[(ci.result == "admitted") & (ci.verification == "verified") & ci.person_id.isin(external_ids)]

    inter = t["interactions"][(t["interactions"].occurred_at <= cut) & t["interactions"].person_id.isin(external_ids)]
    daily = t["daily_marketing"][t["daily_marketing"].activity_date <= cut]

    targets = t["targets"][t["targets"].effective_at <= cut].sort_values("effective_at")
    target = (targets.iloc[-1] if len(targets) else t["targets"].sort_values("effective_at").iloc[0]).to_dict()

    return {"cut": cut, "people": people, "regs": regs, "verified": verified,
            "interactions": inter, "daily": daily, "target": target}


def overview(t, as_of):
    """Headline numbers + targets + pace projection."""
    s = snapshot(t, as_of)
    regs, verified, target = s["regs"], s["verified"], s["target"]
    visitors = verified.person_id.nunique()
    walk_ins = verified[verified.registration_id.isna()].person_id.nunique()
    status = regs.status.value_counts().to_dict()
    spend = float(s["daily"].marketing_spend_inr.sum())

    event_start = t["event"].event_starts_at.iloc[0]
    event_happened = s["cut"] >= event_start

    # Pace projection: registrations expected by the event if the last 7 days' speed continues.
    last7 = regs[regs.registered_at > s["cut"] - pd.Timedelta(days=7)]
    per_day = len(last7) / 7
    days_left = max(0, (event_start.normalize() - pd.Timestamp(as_of).normalize()).days)
    projected_regs = len(regs) + per_day * days_left
    show = safe_div(int(regs.person_id.isin(set(verified.person_id)).sum()), len(regs)) if event_happened else SHOW_RATE_ASSUMPTION

    return {
        "as_of": str(pd.Timestamp(as_of).date()),
        "target_version": target["target_version"],
        "identified_external_people": int(s["people"].person_id.nunique()),
        "identified_goal": int(target["identified_external_people_goal"]),
        "registered_external_people": int(regs.person_id.nunique()),
        "registration_goal": int(target["registration_goal"]),
        "registration_status": {k: int(v) for k, v in status.items()},
        "verified_unique_visitors": int(visitors),
        "of_which_walk_ins_without_registration": int(walk_ins),
        "visitor_goal": int(target["unique_external_visitors_goal"]),
        "marketing_spend_inr": spend,
        "marketing_budget_inr": float(target["marketing_budget_inr"]),
        "budget_used_pct": safe_div(spend, float(target["marketing_budget_inr"])),
        "event_has_started": bool(event_happened),
        "registrations_per_day_last_7d": round(per_day, 1),
        "days_until_event": days_left,
        "projected_registrations_at_event": round(projected_regs),
        "show_rate_used": show,
        "show_rate_is_assumption": not event_happened,
        "projected_visitors": round(projected_regs * (show or 0) + walk_ins),
    }


def funnel(t, as_of):
    s = snapshot(t, as_of)
    regs = s["regs"]
    visitors_from_regs = regs.person_id.isin(set(s["verified"].person_id)).sum()
    return pd.DataFrame({
        "stage": ["1 Identified people", "2 Registered", "3 Confirmed (latest status)", "4 Verified visitors (registered)"],
        "people": [s["people"].person_id.nunique(), regs.person_id.nunique(),
                   int((regs.status == "confirmed").sum()), int(visitors_from_regs)],
    })


def campaign_scorecard(t, as_of):
    """One row per campaign with funnel, cost, rates, a Scale/Change/Stop flag and the main bottleneck."""
    s = snapshot(t, as_of)
    regs, daily, inter = s["regs"], s["daily"], s["interactions"]
    visitor_ids = set(s["verified"].person_id)
    event_happened = s["cut"] >= t["event"].event_starts_at.iloc[0]

    activity = daily.groupby("campaign_name")[["impressions", "clicks", "landing_page_sessions",
                                               "registration_starts", "marketing_spend_inr"]].sum()
    identified = s["people"].groupby("first_campaign_name").person_id.nunique().rename("identified")
    reg_counts = regs.groupby("campaign_name").agg(
        registrations=("person_id", "nunique"),
        confirmed=("status", lambda x: int((x == "confirmed").sum())),
        cancelled=("status", lambda x: int((x == "cancelled").sum())))
    visitors = regs[regs.person_id.isin(visitor_ids)].groupby("campaign_name").person_id.nunique().rename("visitors")
    opt_outs = inter[inter.event_type == "opted_out"].groupby("campaign_name").person_id.nunique().rename("opt_outs")
    brochure_ids = set(inter[inter.event_type == "brochure_download"].person_id)
    brochure = regs[regs.person_id.isin(brochure_ids)].groupby("campaign_name").person_id.nunique().rename("registrants_with_brochure")

    sc = pd.DataFrame(index=t["campaigns"].campaign_name)
    sc = sc.join(t["campaigns"].set_index("campaign_name")[["channel", "owner_name"]])
    for part in [activity, identified, reg_counts, visitors, opt_outs, brochure]:
        sc = sc.join(part)
    sc = sc.fillna(0)
    sc = sc.join(t["campaign_plan"].set_index("campaign_name")[["status", "planned_budget_inr"]])

    spend = sc.marketing_spend_inr
    sc["click_rate"] = sc.clicks / sc.impressions.where(sc.impressions > 0)
    sc["reg_rate"] = sc.registrations / sc.identified.where(sc.identified > 0)
    sc["confirm_rate"] = sc.confirmed / sc.registrations.where(sc.registrations > 0)
    sc["show_rate"] = (sc.visitors / sc.registrations.where(sc.registrations > 0)) if event_happened else None
    sc["opt_out_rate"] = sc.opt_outs / sc.identified.where(sc.identified > 0)
    sc["brochure_rate"] = sc.registrants_with_brochure / sc.registrations.where(sc.registrations > 0)
    sc["cost_per_identified"] = spend / sc.identified.where(sc.identified > 0)
    sc["cost_per_registration"] = spend / sc.registrations.where(sc.registrations > 0)
    sc["cost_per_visitor"] = (spend / sc.visitors.where(sc.visitors > 0)) if event_happened else None

    sc["flag"] = [flag_row(r, event_happened) for _, r in sc.iterrows()]
    sc["bottleneck"] = bottlenecks(sc, event_happened)
    return sc.reset_index().rename(columns={"index": "campaign_name"}).round(3)


def flag_row(r, event_happened):
    """The Scale / Change / Stop rule. Returns a word, never only a colour."""
    if r.get("status") == "stopped":
        return "Stopped"
    if r.registrations < RULES["min_registrations_to_judge"]:
        return "Too early"
    if event_happened and pd.notna(r.show_rate):          # after the event: judge on real show-ups
        a = RULES["after_event"]
        too_costly = pd.notna(r.cost_per_visitor) and r.cost_per_visitor >= a["stop_min_cost_per_visitor"]
        if too_costly or r.show_rate < a["stop_max_show_rate"]:
            return "Stop"
        if pd.notna(r.cost_per_visitor) and r.cost_per_visitor <= a["scale_max_cost_per_visitor"] \
                and r.show_rate >= a["scale_min_show_rate"]:
            return "Scale"
        return "Change"
    b = RULES["before_event"]
    if (pd.notna(r.cost_per_registration) and r.cost_per_registration >= b["stop_min_cost_per_reg"]) \
            or r.opt_out_rate > b["stop_max_opt_out_rate"]:
        return "Stop"
    if pd.notna(r.cost_per_registration) and r.cost_per_registration <= b["scale_max_cost_per_reg"] \
            and r.confirm_rate >= b["scale_min_confirm_rate"]:
        return "Scale"
    return "Change"


def bottlenecks(sc, event_happened):
    """For each campaign: which step converts worst COMPARED WITH the all-campaign average."""
    steps = {"identified → registered": "reg_rate", "registered → confirmed": "confirm_rate"}
    if event_happened:
        steps["registered → visited"] = "show_rate"
    out = []
    for _, r in sc.iterrows():
        worst, worst_gap = "none", 0.0
        for label, col in steps.items():
            avg = sc[col].mean()
            if pd.notna(r[col]) and avg:
                gap = r[col] / avg - 1          # e.g. -0.27 = 27% below average
                if gap < worst_gap:
                    worst, worst_gap = label, gap
        out.append(f"{worst} ({worst_gap:+.0%} vs avg)" if worst != "none" else "none below average")
    return out


def daily_registrations(t, as_of, campaign_name=None):
    """Cumulative registrations per day (optionally for one campaign) + straight-line pace to goal."""
    s = snapshot(t, as_of)
    regs = s["regs"] if not campaign_name else s["regs"][s["regs"].campaign_name == campaign_name]
    per_day = regs.groupby(regs.registered_at.dt.normalize()).size()
    start = t["event"].history_start.iloc[0].normalize()
    days = pd.date_range(start, pd.Timestamp(as_of).normalize(), freq="D")
    out = pd.DataFrame({"registrations (cumulative)": per_day.reindex(days, fill_value=0).cumsum()}, index=days)
    if not campaign_name:
        goal = s["target"]["registration_goal"]
        total_days = (t["event"].event_starts_at.iloc[0].normalize() - start).days or 1
        out["goal pace"] = [min(goal, goal * (d - start).days / total_days) for d in days]
    return out


def daily_marketing(t, as_of, campaign_name=None, start=None, end=None):
    """Daily marketing rows summed by date (anonymous events, not unique people)."""
    d = snapshot(t, as_of)["daily"]
    if campaign_name:
        d = d[d.campaign_name == campaign_name]
    if start:
        d = d[d.activity_date >= pd.Timestamp(start)]
    if end:
        d = d[d.activity_date <= end_of_day(end)]
    cols = ["impressions", "clicks", "landing_page_sessions", "registration_starts", "marketing_spend_inr"]
    return d.groupby(d.activity_date.dt.date)[cols].sum()


def plan_projection(t, as_of):
    """Next-edition model (slide 1): planned budget ÷ cost per person × reg rate × show rate.
    Unit economics come from the data as of `as_of`; spend above what was observed costs DECAY× more."""
    sc = campaign_scorecard(t, as_of).set_index("campaign_name")
    rows = []
    for name, r in sc.iterrows():
        budget = 0 if r.status == "stopped" else float(r.planned_budget_inr or 0)
        if not r.cost_per_identified or pd.isna(r.cost_per_identified):
            rows.append({"campaign_name": name, "planned_budget_inr": budget, "projected_identified": None,
                         "projected_registrations": None, "projected_visitors": None,
                         "note": "no cost history — cannot project"})
            continue
        observed = float(r.marketing_spend_inr)
        base, extra = min(budget, observed), max(0.0, budget - observed)
        ident = base / r.cost_per_identified + extra / (r.cost_per_identified * DECAY)
        show = r.show_rate if pd.notna(r.show_rate) else SHOW_RATE_ASSUMPTION
        regs = ident * (r.reg_rate or 0)
        rows.append({"campaign_name": name, "planned_budget_inr": budget,
                     "projected_identified": round(ident), "projected_registrations": round(regs),
                     "projected_visitors": round(regs * show),
                     "note": "show rate from data" if pd.notna(r.show_rate) else "show rate = assumption"})
    return pd.DataFrame(rows)


def recommendations(t, as_of):
    """Plain rule-based suggestions: move money from 'Stop' campaigns to 'Scale' campaigns."""
    sc = campaign_scorecard(t, as_of)
    stop = sc[sc.flag == "Stop"].campaign_name.tolist()
    scale = sc[sc.flag == "Scale"].sort_values("cost_per_registration").campaign_name.tolist()
    change = sc[sc.flag == "Change"].campaign_name.tolist()
    recs = []
    for name in stop:
        recs.append(f"Cut or pause **{name}** — fails the stop rule; move its budget to: {', '.join(scale[:2]) or 'best performer'}.")
    for name in scale:
        recs.append(f"Scale **{name}** — passes the scale rule (cheap and people show up).")
    for name in change:
        r = sc[sc.campaign_name == name].iloc[0]
        if r.bottleneck.startswith("none"):
            cost = r.cost_per_visitor if pd.notna(r.cost_per_visitor) else r.cost_per_registration
            label = "visitor" if pd.notna(r.cost_per_visitor) else "registration"
            recs.append(f"Fix **{name}** — conversion is average but cost is high (₹{cost:.0f} per {label}); cut cost before adding budget.")
        else:
            recs.append(f"Fix **{name}** — main leak: {r.bottleneck}.")
    return recs
