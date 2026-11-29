"""
copilot.py — the AI Growth Analyst.

How it works (the "tool calling" pattern):
  1. We send the LLM the user's question + a list of TOOLS it may use.
  2. The LLM does NOT guess numbers. It replies "call get_overview(as_of_date=...)".
  3. Our Python runs that tool on the live database and sends the result back.
  4. Steps 2-3 repeat until the LLM has what it needs, then it writes the answer.

So every number comes from metrics.py / SQLite, never from the model's memory.
Actions (new task, budget change) are only PROPOSED here; the user clicks Confirm in the app.

Works with any OpenAI-compatible API: Gemini (free key), OpenAI, Groq, Anthropic.
"""

import ast
import json
import operator
import pandas as pd
from openai import OpenAI

import db
import metrics


# ----------------------------------------------------------------------------
# 1) The tools: plain Python functions the LLM can ask us to run
# ----------------------------------------------------------------------------

def to_records(df):
    """DataFrame -> list of dicts the LLM can read (NaN becomes null)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def tool_get_overview(as_of_date):
    t = metrics.load_all()
    return metrics.overview(t, as_of_date)


def tool_get_campaign_scorecard(as_of_date, campaign_name=None):
    t = metrics.load_all()
    sc = metrics.campaign_scorecard(t, as_of_date)
    if campaign_name:
        sc = sc[sc.campaign_name.str.lower() == campaign_name.lower()]
        if sc.empty:
            return {"error": f"No campaign named '{campaign_name}'.",
                    "known_campaigns": t["campaigns"].campaign_name.tolist()}
    return {"as_of": as_of_date, "rules_used": metrics.RULES, "campaigns": to_records(sc)}


def tool_get_daily_marketing(as_of_date, campaign_name=None, start_date=None, end_date=None):
    t = metrics.load_all()
    d = metrics.daily_marketing(t, as_of_date, campaign_name, start_date, end_date)
    d.index = d.index.astype(str)
    return {"note": "Anonymous daily events (impressions, clicks, sessions) — not unique people.",
            "totals": d.sum().to_dict(), "rows": to_records(d.reset_index().rename(columns={"activity_date": "date"}))[-60:]}


def tool_get_budget_plan(as_of_date):
    t = metrics.load_all()
    p = metrics.plan_projection(t, as_of_date)
    return {"assumptions": {"show_rate_if_no_checkins": metrics.SHOW_RATE_ASSUMPTION,
                            "extra_spend_cost_multiplier": metrics.DECAY},
            "plan": to_records(p), "projected_total_visitors": float(p.projected_visitors.fillna(0).sum())}


def tool_get_recommendations(as_of_date):
    t = metrics.load_all()
    return {"rule_based_recommendations": metrics.recommendations(t, as_of_date)}


def tool_list_tasks(status=None, owner=None):
    tasks = db.read_table("tasks")
    if status:
        tasks = tasks[tasks.status == status]
    if owner:
        tasks = tasks[tasks.owner.fillna("").str.lower().str.contains(owner.lower())]
    return {"tasks": to_records(tasks)}


def tool_run_sql(query):
    try:
        return {"rows": to_records(db.run_select(query))}
    except Exception as e:                      # bad SQL -> tell the LLM so it can fix it
        return {"error": str(e)}


ALLOWED = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def tool_calculate(expression):
    """Safe calculator (LLMs are bad at arithmetic, so they must use this)."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED:
            return ALLOWED[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED:
            return ALLOWED[type(node.op)](ev(node.operand))
        raise ValueError("Only numbers and + - * / ** ( ) are allowed.")
    try:
        return {"expression": expression, "result": round(ev(ast.parse(expression, mode="eval").body), 4)}
    except Exception as e:
        return {"error": str(e)}


def tool_propose_task(pending, title, campaign_name=None, owner=None, due_date=None, reason=None):
    pending.append({"type": "task", "title": title, "campaign_name": campaign_name,
                    "owner": owner, "due_date": due_date, "reason": reason})
    return {"status": "Proposed. Waiting for the user to click Confirm in the app. Not saved yet."}


def tool_propose_plan_change(pending, campaign_name, new_budget_inr=None, new_status=None, reason=None):
    plan = db.read_table("campaign_plan")
    if campaign_name not in plan.campaign_name.tolist():
        return {"error": f"Unknown campaign '{campaign_name}'.", "known": plan.campaign_name.tolist()}
    pending.append({"type": "plan", "campaign_name": campaign_name, "new_budget_inr": new_budget_inr,
                    "new_status": new_status, "reason": reason})
    return {"status": "Proposed. Waiting for the user to click Confirm in the app. Not saved yet."}


# ----------------------------------------------------------------------------
# 2) Tool descriptions the LLM reads (JSON schema, OpenAI format)
# ----------------------------------------------------------------------------

def _tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


DATE = {"type": "string", "description": "YYYY-MM-DD. End of this day is the snapshot. Default: the date selected in the app."}

TOOLS = [
    _tool("get_overview", "Headline numbers on a date: identified people, registrations by latest status, "
          "verified unique visitors, walk-ins, spend vs budget, targets in force, pace projection.",
          {"as_of_date": DATE}),
    _tool("get_campaign_scorecard", "Per-campaign funnel, spend, rates, cost per registration/visitor, "
          "opt-outs, brochure rate, Scale/Change/Stop flag and main bottleneck.",
          {"as_of_date": DATE, "campaign_name": {"type": "string"}}),
    _tool("get_daily_marketing", "Daily impressions, clicks, sessions, form starts and spend for a period, optionally one campaign.",
          {"as_of_date": DATE, "campaign_name": {"type": "string"},
           "start_date": {"type": "string"}, "end_date": {"type": "string"}}),
    _tool("get_budget_plan", "Next-edition budget plan per campaign with projected people, registrations and visitors.",
          {"as_of_date": DATE}),
    _tool("get_recommendations", "Rule-based scale/stop/fix suggestions from the scorecard.", {"as_of_date": DATE}),
    _tool("list_tasks", "Tasks in the execution tracker.",
          {"status": {"type": "string", "enum": ["todo", "doing", "done"]}, "owner": {"type": "string"}}),
    _tool("run_sql", "Read-only SQLite SELECT for questions the other tools don't cover. See schema in instructions.",
          {"query": {"type": "string"}}, ["query"]),
    _tool("calculate", "Arithmetic. ALWAYS use this for any calculation, e.g. '93000/340'.",
          {"expression": {"type": "string"}}, ["expression"]),
    _tool("propose_task", "Propose a task. It is NOT saved until the user confirms in the app.",
          {"title": {"type": "string"}, "campaign_name": {"type": "string"}, "owner": {"type": "string"},
           "due_date": {"type": "string"}, "reason": {"type": "string"}}, ["title"]),
    _tool("propose_plan_change", "Propose a new planned budget and/or status (active/paused/stopped) for a campaign. "
          "NOT saved until the user confirms.",
          {"campaign_name": {"type": "string"}, "new_budget_inr": {"type": "number"},
           "new_status": {"type": "string", "enum": ["active", "paused", "stopped"]},
           "reason": {"type": "string"}}, ["campaign_name"]),
]


def run_tool(name, args, as_of, pending):
    """Route the LLM's tool request to the matching Python function."""
    if "as_of_date" in [p for t in TOOLS if t["function"]["name"] == name
                        for p in t["function"]["parameters"]["properties"]]:
        args["as_of_date"] = args.get("as_of_date") or as_of
    functions = {
        "get_overview": tool_get_overview, "get_campaign_scorecard": tool_get_campaign_scorecard,
        "get_daily_marketing": tool_get_daily_marketing, "get_budget_plan": tool_get_budget_plan,
        "get_recommendations": tool_get_recommendations, "list_tasks": tool_list_tasks,
        "run_sql": tool_run_sql, "calculate": tool_calculate,
    }
    try:
        if name == "propose_task":
            return tool_propose_task(pending, **args)
        if name == "propose_plan_change":
            return tool_propose_plan_change(pending, **args)
        return functions[name](**args)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ----------------------------------------------------------------------------
# 3) The instructions (system prompt) — the analyst's rules
# ----------------------------------------------------------------------------

SCHEMA = """
SQLite tables (duplicates already removed; dates are text 'YYYY-MM-DD HH:MM:SS', IST):
- people(person_id, person_name, person_type[external|internal|staff|test], first_seen_at, first_touch_source, first_campaign_name)
- registrations(registration_id, person_id, campaign_name, registered_at)   -- campaign_name = recorded acquisition source
- registration_history(history_id, registration_id, person_id, status[interested|confirmed|cancelled|waitlisted], effective_at)
  -> status on a date = LATEST row per registration_id with effective_at <= that date
- checkins(event_id, person_id, registration_id, campaign_name, occurred_at, result[admitted|denied|pending], verification[verified|unverified], source[scanner|manual])
  -> real visitor = result='admitted' AND verification='verified'; count DISTINCT person_id
- interactions(interaction_id, person_id, campaign_name, occurred_at, event_type[page_visit|brochure_download|registration_start|event_question_submitted|nurture_email_sent|nurture_email_opened|nurture_email_clicked|opted_out], detail)
- daily_marketing(activity_id, campaign_name, activity_date, impressions, clicks, reported_reach, landing_page_sessions, registration_starts, marketing_spend_inr, platform)
- campaigns(campaign_id, campaign_name, channel, target_audience, objective, owner_name, planned_start_at, planned_end_at)
- targets(effective_at, identified_external_people_goal, registration_goal, unique_external_visitors_goal, marketing_budget_inr, target_version)
- event(event_name, event_starts_at, event_ends_at, history_start, history_end)
- campaign_plan(campaign_name, status, planned_budget_inr, notes)  -- our next-edition plan
- tasks(id, title, campaign_name, owner, due_date, status, created_by, created_at)
Always filter person_type='external' for attendee goals.
run_sql sees ALL dates: add your own date filter (<= the snapshot date, end of day) unless the user asks otherwise.
"""


def system_prompt(as_of):
    return f"""You are the Growth Analyst for the CampusFest attendee campaign. Selected snapshot date: {as_of} (end of day, IST).

HOW TO WORK
- Get every number from tools. Never use outside knowledge or memory for campaign facts.
- Prefer get_overview / get_campaign_scorecard; use run_sql only for questions they don't cover.
- Use the calculate tool for ANY arithmetic, including differences, ratios and percentages.
- If the user names another date, pass it as as_of_date. Never use data after the snapshot date.
- For follow-up questions, reuse the context of the conversation.

HONESTY
- Separate EVIDENCE (numbers from tools) from ASSUMPTIONS or interpretation. Label them.
- Attribution is the recorded registration source; it is correlation, not proof that a campaign CAUSED attendance.
- Summed reach / impressions / clicks are events, not unique people.
- Before the event there are no check-ins, so any show rate is an assumption — say so.
- If the data cannot answer (e.g. age, gender, college names, city of attendees, ticket revenue, sponsor deals,
  satisfaction, incremental/causal uplift, unique reach), say clearly "The data can't answer this" and say what data would be needed.
- If evidence is thin (few registrations, short period), say the conclusion is weak.

ACTIONS
- When the user wants to act, use propose_task or propose_plan_change, then tell them to click Confirm in the
  Copilot panel. Never claim something was saved.

STYLE
- Lead with the answer in one sentence, then the supporting numbers (with ₹ and %), then a recommendation if useful.
- Be short. Use a small table for comparisons.

{SCHEMA}"""


# ----------------------------------------------------------------------------
# 4) The conversation loop
# ----------------------------------------------------------------------------

def ask(question, history, as_of, pending, api_key, model, base_url=None, max_steps=8):
    """Returns (answer_text, list_of_tool_calls_used).
    history = earlier [{'role': 'user'/'assistant', 'content': '...'}] messages, for follow-ups."""
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    messages = [{"role": "system", "content": system_prompt(as_of)}] + history + \
               [{"role": "user", "content": question}]
    used = []
    for _ in range(max_steps):
        response = client.chat.completions.create(model=model, messages=messages, tools=TOOLS, temperature=0.1)
        msg = response.choices[0].message
        if not msg.tool_calls:                                   # no more tools needed -> final answer
            return msg.content or "(empty answer)", used
        # keep the model's tool request in the conversation (model_dump keeps provider extras)
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [tc.model_dump(exclude_none=True) for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            result = run_tool(tc.function.name, args, as_of, pending)
            used.append({"tool": tc.function.name, "args": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(result, default=str)[:15000]})
    return "I needed too many steps for this question. Please ask a narrower question.", used
