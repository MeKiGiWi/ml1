import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROFILE_NAMES = [
    "credit", "monthly_income", "total_dti", "loan", "interest",
    "bankruptcy", "defaults", "unemployed", "homeowner", "payment",
    "history", "networth", "experience", "education", "age_distance",
]
CENTER = np.array([0.65, 0.5, 0.4, 0.3, 1.5, 0.1, 0.1, 0.1, 0.5, 1.5, 1.0, 1.0, 1.5, 0.0, 1.0])
UNIT = np.array([0.1, 0.5, 0.3, 0.3, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0])
APPROVAL_WEIGHTS = np.array([
    7.07360349, -2.20791695, 3.78363473, 2.07336329, 1.88411897,
    1.13673543, 0.5163049, 0.47804334, -0.2389077, -0.18957774,
    -0.26516079, -0.37263423, -0.08761182, -0.15686877, 0.252152,
])
APPROVAL_THRESHOLD = 7.034956682
THETA = np.r_[
    APPROVAL_THRESHOLD - CENTER @ APPROVAL_WEIGHTS,
    -APPROVAL_WEIGHTS * UNIT,
]
STD_FLOOR = 1e-8

REMOVED_BASE_FEATURES = {
    "approval_x_card__income__120000", "card__credit__650", "card__credit__750",
    "num__CheckingAccountBalance", "num__TotalLiabilities", "num__NumberOfOpenCreditLines",
    "num__ApplicationMonth", "card__history__3", "card__util__0.6",
    "cat__MaritalStatus_Divorced", "approval_x_card__income__50000",
    "num__UtilityBillsPaymentHistory", "cat__HomeOwnershipStatus_Other",
    "card__income__50000", "num__LoanDuration", "card__income__80000",
    "num__JobTenure", "approval_x_cr", "num__AnnualIncome", "num__CreditScore",
    "num__DebtToIncomeRatio", "num__TotalAssets", "num__MonthlyIncome",
    "num__Experience", "num__NetWorth", "num__BaseInterestRate",
    "num__MonthlyLoanPayment", "num__TotalDebtToIncomeRatio",
    "cat__MaritalStatus_Widowed", "cat__LoanPurpose_Home", "cat__LoanPurpose_Other",
    "cat__EmploymentStatus_Employed", "cat__EmploymentStatus_Self-Employed",
    "cat__EmploymentStatus_Unemployed", "cat__EducationLevel_Doctorate",
    "cat__EducationLevel_Master", "old__cr", "grade__util", "card__credit__600",
    "card__worth__250000", "card__util__0.4", "card__history__10",
    "card__default2", "card__unemployed", "hinge__credit__2", "hinge__credit__3",
    "hinge__credit__4", "hinge__income__0.5", "hinge__income__1",
    "approval_x_worthlog", "approval_x_card__history__5", "approval_x_card__default2",
    "approval_x_card__unemployed",
}


def old_feature_blocks(df):
    df = df.reset_index(drop=True)
    c = lambda name: df[name].to_numpy(dtype=float)
    credit, income, monthly = c("CreditScore"), c("AnnualIncome"), c("MonthlyIncome")
    worth, dti, tdti = c("NetWorth"), c("DebtToIncomeRatio"), c("TotalDebtToIncomeRatio")
    rate, loan = c("InterestRate"), c("LoanAmount")
    payment, history = c("PaymentHistory"), c("LengthOfCreditHistory")
    util = c("CreditCardUtilizationRate")
    bank, defaults = c("BankruptcyHistory"), c("PreviousLoanDefaults")
    employment_status = df["EmploymentStatus"].astype(str).str.strip().str.lower()
    homeowner = df["HomeOwnershipStatus"].isin(["Own", "Mortgage"]).to_numpy(dtype=float)
    unemployed = (employment_status == "unemployed").to_numpy(dtype=float)
    self_employed = (employment_status == "self-employed").to_numpy(dtype=float)
    employment = employment_status.map({
        "employed": 1, "self-employed": 2, "unemployed": 4,
    }).fillna(2).to_numpy(dtype=float)
    cr = (850 - credit) / 100
    inc = np.log1p(np.maximum(income, 0) / 50000)
    worthlog = np.log1p(np.maximum(worth, 0) / 50000)
    td = np.log1p(np.maximum(tdti, 0))
    pay = (24 - payment) / 5
    cards = {}
    groups = [
        ("credit", credit, [600, 650, 700, 750], np.less_equal),
        ("dti", dti, [0.2, 0.3, 0.4, 0.5], np.greater_equal),
        ("income", income, [30000, 50000, 80000, 120000], np.less_equal),
        ("worth", worth, [50000, 100000, 250000, 500000], np.less_equal),
        ("util", util, [0.2, 0.4, 0.6, 0.8], np.greater_equal),
        ("history", history, [3, 5, 7, 10], np.less_equal),
    ]
    for name, values, thresholds, compare in groups:
        for threshold in thresholds:
            cards[f"card__{name}__{threshold}"] = compare(values, threshold).astype(float)
    cards.update({
        "card__bank": bank,
        "card__default1": (defaults >= 1).astype(float),
        "card__default2": (defaults >= 2).astype(float),
        "card__unemployed": unemployed,
        "card__self_employed": self_employed,
    })
    grades = {
        "credit": np.select([credit >= 750, credit >= 700, credit >= 650, credit >= 600], [1, 2, 3, 4], default=5),
        "dti": np.select([dti < 0.2, dti < 0.3, dti < 0.4, dti < 0.5], [1, 2, 3, 4], default=5),
        "bankruptcy": np.where(bank > 0.5, 5, 1),
        "defaults": np.select([defaults == 0, defaults == 1], [1, 3], default=5),
        "util": np.select([util < 0.2, util < 0.4, util < 0.6, util < 0.8], [1, 2, 3, 4], default=5),
        "history": np.select([history >= 10, history >= 7, history >= 5, history >= 3], [1, 2, 3, 4], default=5),
        "income": np.select([income >= 120000, income >= 80000, income >= 50000, income >= 30000], [1, 2, 3, 4], default=5),
        "networth": np.select([worth >= 500000, worth >= 250000, worth >= 100000, worth >= 50000], [1, 2, 3, 4], default=5),
        "employment": employment,
    }
    risk = np.einsum(
        "ij,j->i", np.column_stack(list(grades.values())),
        np.array([3, 2, 3, 3, 1, 1, 1, 2, 1]),
    )
    static = {
        "old__risk": risk, "old__cr": cr, "old__inc": inc,
        "old__worthlog": worthlog, "old__log_tdti": td, "old__pay": pay,
    }
    static.update({f"grade__{key}": value for key, value in grades.items()})
    static.update(cards)
    interactions = {
        "cr": cr, "inc": inc, "worthlog": worthlog, "dti": dti, "td": td,
        "pay": pay, "bankruptcy": bank, "defaults": defaults, "employment": employment,
    }
    static_df = pd.DataFrame(static)
    credit_hinges = np.column_stack([np.maximum(cr - t, 0) for t in [1, 2, 3, 4]])
    income_hinges = np.column_stack([np.maximum(inc - t, 0) for t in [0.5, 1, 1.5]])
    fixed = np.column_stack([static_df.to_numpy(dtype=float), credit_hinges, income_hinges])
    fixed_names = static_df.columns.tolist() + [f"hinge__credit__{t}" for t in [1, 2, 3, 4]] + [f"hinge__income__{t}" for t in [0.5, 1, 1.5]]
    gate_inputs = np.column_stack(list(interactions.values()) + list(cards.values()))
    return fixed, fixed_names, gate_inputs, list(interactions.keys()) + list(cards.keys())


def approval_components(df, median_age):
    c = lambda name: df[name].to_numpy(dtype=float)
    employment = df["EmploymentStatus"].astype(str).str.strip().str.lower()
    education = df["EducationLevel"].astype(str).str.strip().str.lower().map({
        "high school": -2, "associate": -1, "bachelor": 0, "master": 1, "doctorate": 2,
    }).fillna(0).to_numpy(dtype=float)
    unemployed = (employment == "unemployed").to_numpy(dtype=float)
    homeowner = df["HomeOwnershipStatus"].isin(["Own", "Mortgage"]).to_numpy(dtype=float)
    values = np.column_stack([
        c("CreditScore") / 1000, c("MonthlyIncome") / 10000,
        c("TotalDebtToIncomeRatio"), c("LoanAmount") / 100000,
        c("InterestRate") * 10, c("BankruptcyHistory"),
        (c("PreviousLoanDefaults") == 1).astype(float), unemployed, homeowner,
        c("PaymentHistory") / 10, c("LengthOfCreditHistory") / 10,
        c("NetWorth") / 100000, c("Experience") / 10, education,
        np.abs(c("Age") - median_age) / 10,
    ])
    design = np.column_stack([np.ones(len(values)), (values - CENTER) / UNIT])
    return design


def new_features(df):
    return np.column_stack([
        df["LoanAmount"].to_numpy(float) / np.maximum(df["TotalAssets"].to_numpy(float), 1000),
        np.maximum(df["PaymentHistory"].to_numpy(float) - 32, 0),
        np.maximum(df["DebtToIncomeRatio"].to_numpy(float) - 0.1, 0),
    ])


NEW_NAMES = [
    "new__finance__loan_to_assets",
    "new__hinge__PaymentHistory_32",
    "new__hinge__DebtToIncomeRatio_0.1",
]


class RiskScoreFeatureBuilder:
    def fit(self, X):
        self.median_age_ = float(X["Age"].median())
        numeric = X.select_dtypes(include="number").columns.tolist()
        categorical = [column for column in X if column not in numeric]
        self.encoder_ = ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ])
        self.encoder_.fit(X)
        fixed, fixed_names, _, _ = old_feature_blocks(X)
        self.fixed_scaler_ = StandardScaler().fit(fixed)
        base = self._base_transform(X)
        self.base_mean_ = base.mean(axis=0)
        base = base - self.base_mean_
        gate = self._raw_gate(X)
        self.gate_mean_ = gate.mean(axis=0)
        centered = gate - self.gate_mean_
        self.gate_scale_ = np.sqrt(np.mean(centered**2, axis=0) + STD_FLOOR**2)
        new = new_features(X)
        new = np.where(np.isfinite(new), new, np.nan)
        self.new_fill_ = np.nan_to_num(np.nanmedian(new, axis=0))
        new = np.where(np.isfinite(new), new, self.new_fill_)
        self.new_low_, self.new_high_ = np.quantile(new, [0.005, 0.995], axis=0)
        new = np.clip(new, self.new_low_, self.new_high_)
        self.new_scaler_ = StandardScaler().fit(new)
        self.base_names_ = list(self.encoder_.get_feature_names_out()) + fixed_names
        _, _, _, gate_names = old_feature_blocks(X)
        self.gate_names_ = ["loan_approved"] + ["approval_x_" + name for name in gate_names]
        self.names_ = self.base_names_ + self.gate_names_ + NEW_NAMES
        self.selected_indices_ = np.array([
            i for i, name in enumerate(self.names_)
            if name in NEW_NAMES or name not in REMOVED_BASE_FEATURES
        ])
        if not len(self.selected_indices_):
            raise RuntimeError("Feature selection removed every feature")
        return self

    def _base_transform(self, X):
        fixed, _, _, _ = old_feature_blocks(X)
        return np.column_stack([self.encoder_.transform(X), self.fixed_scaler_.transform(fixed)])

    def _raw_gate(self, X):
        _, _, inputs, _ = old_feature_blocks(X)
        probability = ndtr(np.einsum("ij,j->i", approval_components(X, self.median_age_), THETA))
        return probability[:, None] * np.column_stack([np.ones(len(X)), inputs])

    def _transform_new(self, X):
        values = np.where(np.isfinite(new_features(X)), new_features(X), self.new_fill_)
        values = np.clip(values, self.new_low_, self.new_high_)
        return self.new_scaler_.transform(values)

    def transform(self, X, selected=True):
        base = self._base_transform(X) - self.base_mean_
        gate = (self._raw_gate(X) - self.gate_mean_) / self.gate_scale_
        result = np.ascontiguousarray(np.column_stack([base, gate, self._transform_new(X)]), dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError("Feature engineering produced non-finite values")
        return result[:, self.selected_indices_] if selected else result

    def fit_transform(self, X, selected=True):
        return self.fit(X).transform(X, selected=selected)
