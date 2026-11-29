"""Print the key numbers in the terminal — a quick way to check the maths without the UI.
Run:  python check_numbers.py            (or)   python check_numbers.py 2025-03-10
"""
import sys
import pandas as pd
import db
import metrics

db.ensure_database()
as_of = sys.argv[1] if len(sys.argv) > 1 else "2025-04-20"
t = metrics.load_all()

print(f"\n=== OVERVIEW as of {as_of} ===")
for k, v in metrics.overview(t, as_of).items():
    print(f"{k:45s} {v}")

print("\n=== FUNNEL ===")
print(metrics.funnel(t, as_of).to_string(index=False))

print("\n=== CAMPAIGNS ===")
pd.set_option("display.width", 200)
cols = ["campaign_name", "marketing_spend_inr", "registrations", "visitors", "confirm_rate",
        "show_rate", "cost_per_registration", "cost_per_visitor", "flag"]
print(metrics.campaign_scorecard(t, as_of)[cols].to_string(index=False))
