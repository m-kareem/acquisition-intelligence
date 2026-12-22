"""Selected functions from the original monthly scoring notebook, adapted for public use."""
import numpy as np
import pandas as pd


def build_scoring_features(df):
    """
    Apply feature engineering for scoring.
    Assumes input dataframe already contains required raw columns.
    """
    df = df.copy()
    required_cols = [
        "Currentavmvalue",
        "EquityPercent",
        "LOO",
        "Age"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {missing}")
    df["Currentavmvalue_log"] = np.log1p(df["Currentavmvalue"])
    df["is_fully_paid"] = (df["EquityPercent"] == 100).astype(int)
    df["EquityPercent_cont"] = df["EquityPercent"].where(df["EquityPercent"] < 100)
    df["LOO_log"] = np.log1p(df["LOO"])
    df["LOO_missing"] = df["LOO"].isna().astype(int)
    df["Age_capped"] = df["Age"].clip(upper=100)
    df["LOO_log"] = df["LOO_log"].fillna(0)
    df["EquityPercent_cont"] = df["EquityPercent_cont"].fillna(0)
    df["Age_capped"] = df["Age_capped"].fillna(0)
    return df


def apply_clustering(df, model_package):
    df = df.copy()
    features = model_package["cluster_features"]
    missing = set(features) - set(df.columns)
    if missing:
        raise ValueError(f"Missing cluster features: {missing}")
    X = df[features]
    X_scaled = model_package["scaler"].transform(X)
    df["cluster_number"] = model_package["model"].predict(X_scaled)
    return df


def apply_avm_segmentation(df, package):
    """
    Create AVM segments based on (cluster, ownership) rules
    """
    df = df.copy()
    avm_bins = package["avm_bins"]
    df["is_AO"] = (df["owneroccupied"] == 0).astype(int)
    df["CurrentAVM_segment"] = None
    df["cluster_ownership_key"] = list(
        zip(df["cluster_number"], df["is_AO"])
    )
    valid_keys = set(avm_bins.keys())
    mask = df["cluster_ownership_key"].isin(valid_keys)
    df.loc[mask, "avm_threshold"] = (
        df.loc[mask, "cluster_ownership_key"]
        .map(avm_bins)
        .map(lambda x: x[1])
    )
    idx = df.index[mask]
    high_mask = df.loc[idx, "Currentavmvalue"] > df.loc[idx, "avm_threshold"]
    low_mask = df.loc[idx, "Currentavmvalue"] <= df.loc[idx, "avm_threshold"]
    df.loc[idx[high_mask], "CurrentAVM_segment"] = "highAVM"
    df.loc[idx[low_mask], "CurrentAVM_segment"] = "lowAVM"
    df.drop(columns=["cluster_ownership_key"], inplace=True, errors="ignore")
    return df


def apply_priority_mapping(df, package):
    """
    Map cluster + ownership + AVM segment → priority_rank
    """
    df = df.copy()
    mapping = package["priority_mapping"]
    required_cols = ["cluster_number", "is_AO", "CurrentAVM_segment"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns for priority mapping: {missing_cols}")

    def build_key(row):
        cluster = int(row["cluster_number"])
        is_ao = int(row["is_AO"])
        avm = row["CurrentAVM_segment"]
        ownership = "AO" if is_ao else "OO"
        base = f"{cluster}_{ownership}"
        return base if pd.isna(avm) else f"{base}_{avm}"

    df["priority_key"] = df.apply(build_key, axis=1)
    df["priority_rank"] = df["priority_key"].map(mapping)
    missing = df["priority_rank"].isna()
    if missing.any():
        raise ValueError("Missing segment mapping")
    df.drop(columns=["priority_key"], inplace=True)
    return df


def apply_owner_priority_dedupe(df):
    """
    Select the highest-priority property
    for each owner.
    Returns
    -------
    df_campaign
        One row per owner.
    property_priorities
        Full property-level dataset.
    """
    df = df.copy()
    property_priorities = df.copy()
    df.sort_values(
        by=[
            "OwnerID",
            "FinalPriorityRank"
        ],
        ascending=True,
        inplace=True
    )
    df_campaign = (
        df
        .drop_duplicates(
            subset=["OwnerID"],
            keep="first"
        )
        .copy()
    )
    return (
        df_campaign,
        property_priorities
    )


def apply_budget_limits(
    mailfile,
    budget,
):
    """
    Apply the monthly mailing budget.
    Parameters
    ----------
    mailfile : pandas.DataFrame
        Output of build_mailfile().
        The dataframe must already be sorted according to the
        business rules.
    budget : int
        Maximum number of mail pieces allowed for this market.
    Returns
    -------
    pandas.DataFrame
        Final mailfile containing only the properties selected
        within the available budget.
    """
    mailfile = mailfile.copy()
    if budget is None:
        raise ValueError(
            "Budget must be provided."
        )
    if budget < 0:
        raise ValueError(
            "Budget must be >= 0."
        )
    mailfile = (
        mailfile
        .reset_index(drop=True)
    )
    mailfile["MailingRank"] = (
        mailfile.index + 1
    )
    mailfile = (
        mailfile
        .head(budget)
        .copy()
    )
    return mailfile
