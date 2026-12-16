import numpy as np
import pandas as pd

TARGET = "RiskScore"


class MyScaler:
    def __init__(self, method="zscore"):
        self.method = method

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if self.method == "zscore":
            self.center_, scale = X.mean(axis=0), X.std(axis=0)
        elif self.method == "minmax":
            self.center_, scale = X.min(axis=0), np.ptp(X, axis=0)
        else:
            raise ValueError("method must be 'zscore' or 'minmax'")
        self.scale_ = np.where(scale == 0, 1.0, scale)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.center_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def calculate_loan_amount(df):
    payment = df["MonthlyLoanPayment"].astype(float)
    rate = df["InterestRate"].astype(float) / 12
    duration = df["LoanDuration"].astype(float)
    result = pd.Series(np.nan, index=df.index)
    valid = payment.notna() & rate.notna() & duration.notna() & (rate >= 0) & (duration > 0)
    zero_rate = valid & (rate == 0)
    positive_rate = valid & (rate > 0)
    result.loc[zero_rate] = payment.loc[zero_rate] * duration.loc[zero_rate]
    r, n = rate.loc[positive_rate], duration.loc[positive_rate]
    p = payment.loc[positive_rate]
    result.loc[positive_rate] = p * -np.expm1(-n * np.log1p(r)) / r
    return result


def restore_by_formulas(df, validate=False):
    df = df.copy()
    formulas = {
        "LoanAmount": calculate_loan_amount,
        "MonthlyDebtPayments": lambda x: (
            x["TotalDebtToIncomeRatio"] * x["MonthlyIncome"] - x["MonthlyLoanPayment"]
        ),
    }
    for column, formula in formulas.items():
        calculated = formula(df)
        known = df[column].notna() & calculated.notna() & np.isfinite(calculated)
        if validate:
            errors = (df.loc[known, column] - calculated.loc[known]).abs()
            agreement = (errors < 1e-5).mean()
            if known.sum() <= 100 or agreement <= 0.999:
                raise ValueError(f"Formula for {column} is not reliable")
        missing = df[column].isna() & calculated.notna() & np.isfinite(calculated)
        values = calculated.loc[missing].copy()
        integer = (values - np.rint(values)).abs() < 1e-6
        values.loc[integer] = np.rint(values.loc[integer])
        df.loc[missing, column] = values
    return df


def load_train(path):
    train = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
    train = train.dropna(how="all").copy()
    train[TARGET] = pd.to_numeric(train[TARGET], errors="coerce")
    train = train.loc[train[TARGET].between(0, 100)]
    train = train.drop_duplicates().reset_index(drop=True)
    return restore_by_formulas(train, validate=True).dropna().reset_index(drop=True)


def load_test(path):
    return restore_by_formulas(pd.read_csv(path).replace([np.inf, -np.inf], np.nan))


def split_features(df):
    X = df.drop(columns=[TARGET, "ID"], errors="ignore").copy()
    if "ApplicationDate" in X:
        dates = pd.to_datetime(X.pop("ApplicationDate"), errors="coerce")
        X["ApplicationYear"] = dates.dt.year.astype(float)
        X["ApplicationMonth"] = dates.dt.month.astype(float)
        X["ApplicationDay"] = dates.dt.day.astype(float)
    for column in X.select_dtypes(include="object"):
        X[column] = X[column].astype("category")
    if X.isna().any().any():
        raise ValueError("Missing values remain after preprocessing")
    return X
