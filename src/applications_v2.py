"""Build applicant-level indicators and interactions without fitting on the cohort."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import duckdb

from src.data import KEY, fetch

# Fixed categories keep the schema independent of the applicants being scored.
# A missing or unlisted category leaves every indicator in its block at zero.
CATEGORIES = {
    "NAME_EDUCATION_TYPE": {
        "education_higher": "Higher education",
        "education_incomplete": "Incomplete higher",
        "education_secondary": "Secondary / secondary special",
    },
    "OCCUPATION_TYPE": {
        "laborers": "Laborers",
        "sales": "Sales staff",
        "core_staff": "Core staff",
        "managers": "Managers",
        "drivers": "Drivers",
        "technical": "High skill tech staff",
    },
    "NAME_INCOME_TYPE": {
        "income_working": "Working",
        "income_commercial": "Commercial associate",
        "income_pension": "Pensioner",
        "income_state": "State servant",
    },
    "NAME_HOUSING_TYPE": {
        "housing_parents": "With parents",
        "housing_municipal": "Municipal apartment",
        "housing_rented": "Rented apartment",
    },
    "NAME_CONTRACT_TYPE": {"revolving": "Revolving loans"},
    "ORGANIZATION_TYPE": {
        "org_self_employed": "Self-employed",
        "org_business_3": "Business Entity Type 3",
        "org_construction": "Construction",
        "org_government": "Government",
    },
    "NAME_FAMILY_STATUS": {
        "married": "Married",
        "single": "Single / not married",
        "civil_marriage": "Civil marriage",
    },
    "NAME_TYPE_SUITE": {"alone": "Unaccompanied"},
    "FLAG_OWN_CAR": {"owns_car": "Y"},
    "FLAG_OWN_REALTY": {"owns_realty": "Y"},
}

RATIOS = {
    "credit_goods": "AMT_CREDIT / nullif(AMT_GOODS_PRICE, 0)",
    "credit_surplus": "AMT_CREDIT - AMT_GOODS_PRICE",
    "surplus_income": "(AMT_CREDIT - AMT_GOODS_PRICE) / nullif(AMT_INCOME_TOTAL, 0)",
    "annuity_goods": "AMT_ANNUITY / nullif(AMT_GOODS_PRICE, 0)",
    "goods_income": "AMT_GOODS_PRICE / nullif(AMT_INCOME_TOTAL, 0)",
    "income_per_member": "AMT_INCOME_TOTAL / nullif(CNT_FAM_MEMBERS, 0)",
    "credit_per_member": "AMT_CREDIT / nullif(CNT_FAM_MEMBERS, 0)",
    "annuity_per_member": "AMT_ANNUITY / nullif(CNT_FAM_MEMBERS, 0)",
    "child_share": "CNT_CHILDREN / nullif(CNT_FAM_MEMBERS, 0)",
    "occupation_missing": "(OCCUPATION_TYPE is null)::tinyint",
    "employment_missing": "(nullif(DAYS_EMPLOYED, 365243) is null)::tinyint",
    "housing_missing": "(TOTALAREA_MODE is null)::tinyint",
    "documents": " + ".join(f"FLAG_DOCUMENT_{i}" for i in range(2, 22)),
    "social_default_30": "DEF_30_CNT_SOCIAL_CIRCLE / nullif(OBS_30_CNT_SOCIAL_CIRCLE, 0)",
    "social_default_60": "DEF_60_CNT_SOCIAL_CIRCLE / nullif(OBS_60_CNT_SOCIAL_CIRCLE, 0)",
}


def projection() -> str:
    indicators = [
        f"coalesce({field} = '{category}', false)::tinyint as app_{name}"
        for field, values in CATEGORIES.items()
        for name, category in values.items()
    ]
    ratios = [f"{expr} as app_{name}" for name, expr in RATIOS.items()]
    # Available-score summaries ignore missing values. Pair and triple products
    # require all participating scores. The weighted mean rescales by coverage.
    scores = """
        3 - list_count(scores) as ext_missing,
        list_min(scores) as ext_min,
        list_max(scores) as ext_max,
        list_max(scores) - list_min(scores) as ext_range,
        list_stddev_pop(scores) as ext_std,
        list_sum(scores) as ext_sum,
        (coalesce(e1,0) + 2*coalesce(e2,0) + 3*coalesce(e3,0)) /
        nullif((e1 is not null)::int + 2*(e2 is not null)::int +
               3*(e3 is not null)::int, 0) as ext_weighted_123,
        e1 * e2 as ext_product_12,
        e1 * e3 as ext_product_13,
        e2 * e3 as ext_product_23,
        e1 * e2 * e3 as ext_product_123,
        e2 - e3 as ext_difference_23
    """
    return ",\n".join([KEY, *indicators, *ratios, scores])


def build(path: Path = Path("home.zip")) -> Path:
    fetch(path)
    output = Path("artifacts/applications_v2.parquet")
    output.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        stage = Path(folder).resolve().relative_to(Path.cwd().resolve())
        csv = stage / "applications.csv"
        result = stage / output.name
        with ZipFile(path) as archive:
            (name,) = [
                n
                for n in archive.namelist()
                if Path(n).name.lower() == "application_train.csv"
            ]
            with archive.open(name) as source, csv.open("wb") as target:
                shutil.copyfileobj(source, target, 1024**2)

        with duckdb.connect(config={"threads": 1, "memory_limit": "280MB"}) as db:
            db.execute(f"""
                copy (
                    select {projection()} from (
                        select *, EXT_SOURCE_1::double e1, EXT_SOURCE_2::double e2,
                            EXT_SOURCE_3::double e3, [e1, e2, e3] scores
                        from read_csv('{csv.as_posix()}', sample_size=50000, buffer_size=4194304)
                    )
                ) to '{result.as_posix()}' (format parquet)
            """)
            count, unique = db.execute(
                f"select count(*), count(distinct {KEY}) from '{result.as_posix()}'"
            ).fetchone()
            if not count or count != unique:
                raise ValueError("Expected unique, non-null applicant IDs")
        result.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=Path("home.zip"))
    print(build(parser.parse_args().archive))
