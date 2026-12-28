"""Compare the requested loan with each applicant's prior borrowing."""

import numpy as np


def ratio(numerator, denominator):
    """Keep absent history distinct from zero exposure."""
    out = np.full_like(numerator, np.nan, dtype=np.float32)
    return np.divide(numerator, denominator, out=out, where=denominator > 0)


def changes(x):
    credit = x["AMT_CREDIT"]
    payment = x["AMT_ANNUITY"]
    income = x["AMT_INCOME_TOTAL"]
    previous = x["h2_recent_approved_credit"]
    debt = x["bur_active_debt"]
    recent_payment = x["h3_recent_mean_amount"]
    return {
        "change_credit_latest": ratio(credit, x["h2_latest_credit"]),
        "change_credit_recent": ratio(credit, previous),
        "change_credit_peak": ratio(credit, x["h2_AMT_CREDIT_max"]),
        "change_payment_recent": ratio(payment, x["h2_recent_approved_annuity"]),
        "change_payment_peak": ratio(payment, x["h3_AMT_INSTALMENT_max"]),
        "change_payment_typical": ratio(payment, recent_payment),
        "change_recent_paid_income": ratio(x["h3_recent_sum_amount"], income),
        "change_term_latest": ratio(x["term_proxy"], x["h2_latest_term"]),
        "change_payment_rate": ratio(payment, credit)
        - x["h2_approved_installment_ratio"],
        "change_history_income": ratio(debt, income),
        "change_requested_vs_debt": ratio(credit, debt),
        "change_total_income": ratio(debt + credit, income),
        "change_bureau_vs_requested": ratio(x["bur_active_credit"], credit),
        "change_max_overdue_income": ratio(x["bur_max_overdue_amount"], income),
        "change_recent_loans_income": ratio(x["bur_recent_credit"], income),
        "change_inquiry_balance": x["AMT_REQ_CREDIT_BUREAU_YEAR"]
        - x["bur_recent_count"],
        "change_recent_payment_gap": x["h3_recent_late_share"]
        - x["h3_recent_90d_late_share"],
        "change_phone_job": x["DAYS_LAST_PHONE_CHANGE"] - x["DAYS_EMPLOYED"],
        "change_id_phone": x["DAYS_ID_PUBLISH"] - x["DAYS_LAST_PHONE_CHANGE"],
        "change_registration_job": x["DAYS_REGISTRATION"] - x["DAYS_EMPLOYED"],
        "change_refusal_approval": x["h2_days_since_refusal"]
        - x["h2_days_since_approval"],
        "change_job_history": -x["DAYS_EMPLOYED"] + x["h1_DAYS_CREDIT_min"],
    }
