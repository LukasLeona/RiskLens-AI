"""Reference distributions for credit terms use fit rows only."""

import json

import numpy as np
import pandas as pd

from src.changes import changes, ratio
from src.cohort_v3 import ROOT, iter_blocks, read_split


def offer_context(x, fit):
    """Capture product repetition and departures from comparable loan prices."""
    price = x["AMT_GOODS_PRICE"]
    credit = x["AMT_CREDIT"]
    due = x["AMT_ANNUITY"]
    term = x["term_proxy"]
    a = pd.DataFrame(
        {
            "price": price,
            "credit": credit,
            "due": due,
            "term": term,
            "term_bin": term.round(1),
            "price_bin": (price / 45000).round(),
            "premium": x["app_credit_goods"].round(3),
            "income": x["AMT_INCOME_TOTAL"],
            "revolving": x["app_revolving"],
        }
    )
    out = {}
    for field in ["price", "credit", "due", "term_bin", "premium"]:
        counts = a[field].iloc[fit].value_counts()
        out["offer_frequency_" + field] = (
            a[field]
            .map(counts)
            .where(a[field].isna(), a[field].map(counts).fillna(0))
            .to_numpy(dtype="float32")
        )
    for keys, value in [
        (["price_bin", "revolving"], "due"),
        (["price_bin", "revolving"], "income"),
        (["credit"], "term"),
        (["premium"], "term"),
    ]:
        ref = a.iloc[fit].groupby(keys)[value].agg(["count", "median"])
        typical = a[keys].join(ref[ref["count"] >= 30], on=keys)["median"].to_numpy()
        out["offer_relative_" + value + "_by_" + keys[0]] = ratio(
            a[value].to_numpy(), typical
        )
    out.update(
        offer_round_price=np.remainder(price, 45000),
        offer_round_payment=np.remainder(due, 450),
        offer_difference_approved=credit - x["loan_approved_credit_last"],
        offer_relative_approved=ratio(credit, x["loan_approved_credit_last"]),
        offer_premium_change=x["app_credit_goods"]
        - x["loan_approved_price_ratio_mean"],
        offer_new_to_refused=ratio(credit, x["loan_refused_request_last"]),
        offer_relative_term=ratio(term, x["loan_approved_term_last"]),
    )
    return out


def build():
    (ROOT / "columns.json").unlink(missing_ok=True)
    schema = json.loads((ROOT / "blocks.json").read_text())
    fit = read_split()["fit"]
    x = {
        k: values[:, j]
        for values, keys in iter_blocks(schema)
        for j, k in enumerate(keys)
    }
    derived = {**changes(x), **offer_context(x, fit)}
    if set(derived).intersection(x):
        raise ValueError("Feature name collision")
    z = np.column_stack(list(derived.values())).astype("float32")
    if np.isinf(z).any() or np.isnan(z[fit]).all(axis=0).any():
        raise ValueError("Invalid derived features")
    np.save(ROOT / "derived_context.npy", z)
    schema["derived_context"] = list(derived)
    temp = ROOT / "columns.part"
    temp.write_text(json.dumps(schema))
    temp.replace(ROOT / "columns.json")
    print("Total inputs", sum(map(len, schema.values())))


if __name__ == "__main__":
    build()
