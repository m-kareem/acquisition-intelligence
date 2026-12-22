"""Selected functions from the original modelling notebook, adapted for public use."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def engineer_features(df, *, is_acquisition=False, max_age_capped=100):
    df = df.copy()
    if is_acquisition:
        df = df.rename(columns={"AVM": "Currentavmvalue"})
    df["Currentavmvalue_log"] = np.log1p(df["Currentavmvalue"])
    if is_acquisition:
        df["Equity"] = pd.to_numeric(
            df["Equity"].astype(str).str.replace("%", "", regex=False),
            errors="coerce"
        )
        equity_col = "Equity"
    else:
        df = df[df["EquityPercent"] <= 100]
        equity_col = "EquityPercent"
    df["is_fully_paid"] = (df[equity_col] == 100).astype(int)
    df["EquityPercent_cont"] = df[equity_col].where(df[equity_col] < 100)
    df["LOO_log"] = np.log1p(df["LOO"])
    df["LOO_missing"] = df["LOO"].isna().astype(int)
    df["Age_missing"] = df["Age"].isna().astype(int)
    df["Age_capped"] = df["Age"].clip(upper=max_age_capped)
    if is_acquisition:
        df["is_AO"] = (df["ListType"] == "AO").astype(int)
    else:
        df["is_AO"] = (df["FinalOwnerType"] == "AO").astype(int)
    return df


def normalize_features(df, cols):
    X = df[cols].copy()
    X.loc[X['LOO_log'].isna(),
            'LOO_log'] = 0
    X.loc[X['EquityPercent_cont'].isna(),
                'EquityPercent_cont'] = 0
    X.loc[X['Age_capped'].isna(),
                'Age_capped'] = 0
    return X


def stratified_sample(df, sample_size, random_state):
    sample_frac = min(1.0, sample_size / len(df))
    return (
        df
        .groupby(["AVM_bin", "LOO_missing", "Age_missing"], group_keys=False, observed=False)
        .sample(frac=sample_frac, random_state=random_state)
    )


def train_kmeans(df, features, n_clusters, random_state):
    X = normalize_features(df, features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10
    )
    model.fit(X_scaled)
    return model, scaler


def apply_model(df, model, scaler, features):
    df = df.copy()
    if df.empty:
        df["cluster"] = pd.Series(dtype=int)
        return df
    X = normalize_features(df, features)
    df["cluster"] = model.predict(scaler.transform(X))
    return df


def compute_cluster_roi(df_combined, df_acquired):
    df_mail = (
        df_combined
        .groupby(["cluster", "is_AO"])
        .size()
        .reset_index(name="mail_count")
    )
    df_conv = (
        df_acquired
        .groupby(["cluster", "is_AO"])
        .agg(
            total_margin=("Gross Margin", "sum"),
            number_conversions=("Gross Margin", "count")
        )
        .reset_index()
    )
    roi = df_mail.merge(df_conv, on=["cluster", "is_AO"], how="left")
    roi["total_margin"] = roi["total_margin"].fillna(0)
    roi["number_conversions"] = roi["number_conversions"].fillna(0)
    roi["ROI"] = roi["total_margin"] / roi["mail_count"]
    roi["ownership_type"] = roi["is_AO"].map({1: "AO", 0: "OO"})
    roi = roi.drop("is_AO", axis=1)
    return roi.sort_values("ROI", ascending=False)


def assign_subcluster(df_combined, df_acquired, cluster_roi, *, minimum_conversions, minimum_mail):
    """
    Assign sub-clusters using consistent AVM bins across datasets.
    """
    df_combined = df_combined.copy()
    df_acquired = df_acquired.copy()
    avm_bins = {}
    df_combined["sub_cluster"] = (
        df_combined["cluster"].astype(str) + "_" +
        df_combined["is_AO"].map({1: "AO", 0: "OO"})
    )
    df_acquired["sub_cluster"] = (
        df_acquired["cluster"].astype(str) + "_" +
        df_acquired["is_AO"].map({1: "AO", 0: "OO"})
    )
    for _, row in cluster_roi.iterrows():
        cluster_id = row["cluster"]
        is_ao = 1 if row["ownership_type"] == "AO" else 0
        conversions = row["number_conversions"]
        if conversions < minimum_conversions:
            continue
        mask_combined = (
            (df_combined["cluster"] == cluster_id) &
            (df_combined["is_AO"] == is_ao)
        )
        mask_stuck = (
            (df_acquired["cluster"] == cluster_id) &
            (df_acquired["is_AO"] == is_ao)
        )
        df_comb_segment = df_combined.loc[mask_combined]
        if len(df_comb_segment) < minimum_mail:
            continue
        try:
            _, bin_edges = pd.qcut(
                df_comb_segment["Currentavmvalue"],
                q=2,
                retbins=True,
                duplicates="drop"
            )
            if len(bin_edges) != 3:
                continue
            avm_bins[(cluster_id, is_ao)] = bin_edges
            labels = ["lowAVM", "highAVM"][:len(bin_edges) - 1]
            df_combined.loc[mask_combined, "sub_cluster"] = (
                df_comb_segment["cluster"].astype(str) + "_" +
                df_comb_segment["is_AO"].map({1: "AO", 0: "OO"}) + "_" +
                pd.cut(
                    df_comb_segment["Currentavmvalue"],
                    bins=bin_edges,
                    labels=labels,
                    include_lowest=True
                ).astype(str)
            )
            df_acquired.loc[mask_stuck, "sub_cluster"] = (
                df_acquired.loc[mask_stuck, "cluster"].astype(str) + "_" +
                df_acquired.loc[mask_stuck, "is_AO"].map({1: "AO", 0: "OO"}) + "_" +
                pd.cut(
                    df_acquired.loc[mask_stuck, "Currentavmvalue"],
                    bins=bin_edges,
                    labels=labels,
                    include_lowest=True
                ).astype(str)
            )
        except ValueError:
            continue
    return df_combined, df_acquired, avm_bins


def compute_subcluster_roi(df_combined, df_acquired):
    df_mail = (
        df_combined
        .groupby("sub_cluster")
        .size()
        .reset_index(name="mail_count")
    )
    df_conv = (
        df_acquired
        .groupby("sub_cluster")
        .agg(
            total_margin=("Gross Margin", "sum"),
            number_conversions=("Gross Margin", "count")
        )
        .reset_index()
    )
    roi = df_mail.merge(df_conv, on="sub_cluster", how="left")
    roi["total_margin"] = roi["total_margin"].fillna(0)
    roi["number_conversions"] = roi["number_conversions"].fillna(0)
    roi["ROI"] = roi["total_margin"] / roi["mail_count"]
    roi["market_rank"] = (
        roi["ROI"]
        .rank(method="dense", ascending=False)
        .astype(int)
    )
    return roi


def assign_priority_bands(roi_df: pd.DataFrame, priority_bands: pd.DataFrame) -> pd.DataFrame:
    """
    Assign business priority bands based on configurable ROI thresholds.
    Expected columns in priority_bands:
        PriorityRank
        ROI_Min
        ROI_Max
    """
    roi_df = roi_df.copy()
    roi_df["priority_rank"] = pd.NA
    for _, band in priority_bands.iterrows():
        lower = band["ROI_Min"]
        upper = band["ROI_Max"]
        label = band["PriorityRank"]
        if pd.isna(lower) and pd.isna(upper):
            raise ValueError(
                f"Priority '{label}' has both ROI_Min and ROI_Max missing."
            )
        if pd.isna(lower):
            mask = roi_df["ROI"] < upper
        elif pd.isna(upper):
            mask = roi_df["ROI"] >= lower
        else:
            mask = (
                (roi_df["ROI"] >= lower)
                &
                (roi_df["ROI"] < upper)
            )
        roi_df.loc[mask, "priority_rank"] = label
    unassigned = roi_df["priority_rank"].isna()
    if unassigned.any():
        raise ValueError(
            "Some ROI values were not assigned a priority band.\n\n"
            f"Unassigned ROI values:\n"
            f"{roi_df.loc[unassigned, ['sub_cluster', 'ROI']]}"
        )
    return roi_df
