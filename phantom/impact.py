"""Scenario arithmetic. Every input is an assumption the team must state."""


def annual(episodes, months, precision, units_per_day, price, margin_rate, days_saved,
           substitution, checks_per_year, minutes_per_check, wage_per_hour):
    true = episodes * precision * 12 / months  # only true detections create benefit
    revenue = true * units_per_day * price * days_saved * (1 - substitution)
    gross_margin = revenue * margin_rate
    check_cost = checks_per_year * minutes_per_check / 60 * wage_per_hour  # all checks cost money
    return {"true_episodes": true, "revenue_recovered": revenue, "gross_margin": gross_margin,
            "check_cost": check_cost, "net": gross_margin - check_cost}
