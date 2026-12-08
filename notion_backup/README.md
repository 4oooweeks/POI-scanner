# Monthly review v1 (Dec 8 2026) restore point
- Code: git branch `reviews-v1` (notion_reviews.py with collapsed Pareto).
- Page layout of Monthly Reports: monthly_reports_layout_v1.json (apply with Notion update_data_source page_layout).
- Template: "Month Review v1 (Pareto)" template page in Monthly Reports (body: What worked / What didn't / One change for next month).
- Switch back: set repo variable REVIEW_STYLE=v1, restore layout, make the v1 template the default.

# Monthly review v2 (trial, Dec 8 2026)
- Code: review_v2.py, picked when repo variable REVIEW_STYLE is empty or "v2".
- To switch back: set REVIEW_STYLE=v1 (Settings > Secrets and variables > Actions > Variables), apply
  monthly_reports_layout_v1.json, copy the "Month Review v1 (Pareto)" template body into the default template.
- New properties stay (nothing deleted): Trading: Followed plan, Mistake, Emotion, Setup grade, Risk %.
  Monthly Reports: Expectancy R, Expectancy 3M, Adherence, R lost to mistakes, Max drawdown R, Losing streak,
  Risk consistency. Tracked Accounts: Max loss %.
