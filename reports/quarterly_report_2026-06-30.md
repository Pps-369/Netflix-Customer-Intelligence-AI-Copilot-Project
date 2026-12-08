# Quarterly business report — Q2 2026

*Period 2026-04-01 to 2026-06-30, compared with Q1 2026 (2026-01-01 to 2026-03-31). Generated 2026-12-07 19:41 UTC. Interpretation: offline.*

## Part 1 — Calculated facts (from the database)

| metric                            | this_period   | previous_period   | change_pct   | signal   |
|:----------------------------------|:--------------|:------------------|:-------------|:---------|
| Active customers (end of period)  | 6,009         | 6,571             | -8.6%        | worse    |
| New customers                     | —             | 288               | —            |          |
| Churned customers                 | 724           | 656               | +10.4%       | worse    |
| Churn rate (% of active at start) | 11.02%        | 9.45%             | +16.6%       | worse    |
| MRR at period end (USD)           | $81,364.91    | $88,514.29        | -8.1%        | worse    |
| Billed revenue (USD)              | —             | $50,143.12        | —            |          |
| Payment failure rate              | —             | 6.07%             | —            |          |
| Active viewers                    | 6,561         | 6,252             | +4.9%        |          |
| Watch minutes                     | 1,078,350     | 714,619           | +50.9%       | better   |
| Minutes per viewer                | 164.4         | 114.3             | +43.8%       | better   |
| Support tickets                   | 853           | 586               | +45.6%       | worse    |
| Average CSAT (1-5)                | 3.24          | 3.27              | -0.9%        |          |
| Average resolution (hours)        | 18.4          | 20.1              | -8.5%        | better   |
| Negative feedback share           | 27.4%         | 30.0%             | -8.7%        | better   |

### Top complaints

| issue_subcategory   | issue_category     |   tickets |   avg_csat |
|:--------------------|:-------------------|----------:|-----------:|
| Buffering           | Streaming Quality  |        63 |       2.89 |
| Failed payment      | Billing & Payments |        58 |       2.78 |
| Refund request      | Billing & Payments |        53 |       3.08 |
| Invoice question    | Billing & Payments |        51 |       3    |
| App crashing        | Streaming Quality  |        50 |       3.21 |

### Top churn reasons

| churn_reason               |   churned_customers |
|:---------------------------|--------------------:|
| Too expensive              |                 140 |
| Found alternative platform |                  99 |
| Not enough content         |                  79 |
| No longer needed           |                  69 |
| Technical issues           |                  67 |

### Churn by plan

| plan_name   |   active_at_start |   churned |   churn_rate_pct |
|:------------|------------------:|----------:|-----------------:|
| Basic       |              2748 |       331 |            12.05 |
| Premium     |              1345 |       130 |             9.67 |
| Standard    |              2478 |       263 |            10.61 |

### Current risk snapshot (model scores, all active customers)

- High-risk customers: 462
- Medium-risk customers: 1,949
- 12-month revenue at risk: $226,317.45

### Data notes

- Registrations data only partly covers this period (available 2019-01-01 to 2026-05-31).
- Payments data only partly covers this period (available 2019-01-01 to 2026-05-31).

## Part 2 — AI interpretation

> Written from the facts above. Numbers in this section are checked against Part 1.

### Executive summary

In Q2 2026, the business ended with 6,009 active customers. 724 customers churned, a churn rate of 11.02% (+16.6% vs the previous period). MRR at period end was $81,364.91.

### Key findings

- Churn rate (% of active at start): 11.02% (+16.6% vs previous)
- MRR at period end (USD): $81,364.91 (-8.1% vs previous)
- Minutes per viewer: 164.4 (+43.8% vs previous)
- Average CSAT (1-5): 3.24 (-0.9% vs previous)
- Top complaint: Buffering (63 tickets).
- Most common churn reason: Too expensive (140 customers).

### Risks

- Active customers (end of period) moved the wrong way: 6,009 vs 6,571 (-8.6%).
- Churned customers moved the wrong way: 724 vs 656 (+10.4%).
- Churn rate (% of active at start) moved the wrong way: 11.02% vs 9.45% (+16.6%).
- MRR at period end (USD) moved the wrong way: $81,364.91 vs $88,514.29 (-8.1%).
- Support tickets moved the wrong way: 853 vs 586 (+45.6%).
- 462 active customers are High churn risk, with $226,317.45 of 12-month revenue at risk across all active customers.

### Recommendations

- Prioritise the High-risk list on the Churn Prediction page for retention outreach this week.
- Review staffing and scripts for the top complaint categories to bring CSAT back up.
