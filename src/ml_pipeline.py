"""Four stage ML Pipeline"""
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd



class CreditPipeline:
    """
    Four-stage ML Pipeline

    Stages:
      1. Anomaly Detection
      2. Preprocessing
      3. Clustering
      4. Classification
      5. Regression
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

        # Schema definition
        self.num_features = [
            "loan_amnt",
            "annual_inc",
            "dti",
            "revol_util",
            "fico_range_high",
            "open_acc",
            "total_acc",
        ]
        self.numeric_features = None
        self.cat_features = [
            "term",
            "grade",
            "home_ownership",
            "verification_status",
            "purpose",
            "addr_state",
        ]

        # Preprocessing parameters
        self.mean_ = None
        self.std_ = None
        self.cat_categories_ = {}
        self.encoded_cat_features = [
            "term",
            "grade",
            "home_ownership",
            "verification_status",
            "purpose",
        ]
        self.id_regimes = 10
        self.id_edges_ = None
        self.classification_feature_mean_ = None
        self.classification_feature_std_ = None
        self.regression_feature_mean_ = None
        self.regression_feature_std_ = None
        self.regression_feature_impute_ = None
        self.threshold_ = 0.27

        # Model weights
        self.centroids_ = None
        self.log_reg_weights = None
        self.log_reg_bias = None
        self.ridge_weights = None
        self.ridge_bias = None
        self.regression_mean_ = None
        self.regression_y_mean_ = None
        self.ridge_alpha_ = None
        self.rate_range_ = None

    # -------------------------------------------------------------------------
    # STAGE 1: Anomaly Detection (Any suitable approach)
    # -------------------------------------------------------------------------
    def stage1_detect_anomalies(
        self, df: pd.DataFrame, contamination: float = 0.05
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """
        Detects invalid records and robust numerical outliers.
        Returns cleaned DataFrame and binary mask (1 = clean, 0 = anomaly).
        """
        valid_grades = ("A", "B", "C", "D", "E", "F", "G")
        valid_home = ("RENT", "OWN", "MORTGAGE", "ANY", "OTHER", "NONE")
        valid_terms = (36, 60)
        valid_verification = ("Not Verified", "Source Verified", "Verified")
        valid_purposes = (
            "car",
            "credit_card",
            "debt_consolidation",
            "educational",
            "home_improvement",
            "house",
            "major_purchase",
            "medical",
            "moving",
            "other",
            "renewable_energy",
            "small_business",
            "vacation",
            "wedding",
        )
        valid_states = tuple(
            "AK AL AR AZ CA CO CT DC DE FL GA HI IA ID IL IN KS KY LA MA MD ME MI MN MO "
            "MS MT NC ND NE NH NJ NM NV NY OH OK OR PA RI SC SD TN TX UT VA VT WA WI WV "
            "WY".split()
        )
        loan_amnt_range = (500, 40000)
        fico_range = (300, 850)
        dti_range = (-1, 999)
        if not 0.0 <= contamination <= 1.0:
            raise ValueError("contamination must be between 0 and 1")
        n_rows = len(df)
        scores = np.zeros(n_rows, dtype=float)
        invalid = np.zeros(n_rows, dtype=bool)
        allowed = {
            "grade": valid_grades,
            "home_ownership": valid_home,
            "term": valid_terms,
            "verification_status": valid_verification,
            "purpose": valid_purposes,
            "addr_state": valid_states,
        }
        for col, values in allowed.items():
            invalid |= ~df[col].isin(values).to_numpy()

        for col in self.num_features:
            x = df[col].to_numpy(dtype=float)
            finite = np.isfinite(x)
            invalid |= ~finite
            if finite.any():
                center = np.median(x[finite])
                mad = np.median(np.abs(x[finite] - center))
                scale = 1.4826 * mad
                if scale <= np.finfo(float).eps:
                    q25, q75 = np.percentile(x[finite], [25, 75])
                    scale = (q75 - q25) / 1.349
                if scale > np.finfo(float).eps:
                    z = np.zeros(n_rows, dtype=float)
                    z[finite] = np.abs(x[finite] - center) / scale
                    scores = np.maximum(scores, z)
                else:
                    scores[finite & (np.abs(x - center) > 1e-12)] = np.inf

        loan = df["loan_amnt"].to_numpy(dtype=float)
        income = df["annual_inc"].to_numpy(dtype=float)
        dti = df["dti"].to_numpy(dtype=float)
        fico = df["fico_range_high"].to_numpy(dtype=float)
        open_acc = df["open_acc"].to_numpy(dtype=float)
        total_acc = df["total_acc"].to_numpy(dtype=float)
        invalid |= (loan < loan_amnt_range[0]) | (loan > loan_amnt_range[1])
        invalid |= income <= 0
        invalid |= (dti < dti_range[0]) | (dti > dti_range[1])
        invalid |= (fico < fico_range[0]) | (fico > fico_range[1])
        invalid |= df["revol_util"].to_numpy(dtype=float) < 0
        invalid |= (open_acc < 0) | (total_acc < 0)
        invalid |= open_acc > total_acc

        scores[invalid] = np.inf
        candidates = invalid | (scores > 3.5)
        max_remove = int(np.floor(contamination * n_rows))
        bad = np.zeros(n_rows, dtype=bool)
        if max_remove and candidates.any():
            ranked = np.argsort(-scores, kind="stable")
            selected = ranked[candidates[ranked]][:max_remove]
            bad[selected] = True

        is_clean_mask = (~bad).astype(int)
        df_clean = df.loc[~bad].reset_index(drop=True)
        return df_clean, is_clean_mask

    # -------------------------------------------------------------------------
    # Custom Feature Preprocessing (Any suitable approach)
    # -------------------------------------------------------------------------
    def _numeric_block(self, df: pd.DataFrame) -> np.ndarray:
        """Transform only the seven original numeric predictors."""
        return np.column_stack(
            [
                np.log(np.maximum(df["loan_amnt"].to_numpy(dtype=float), 1.0)),
                np.log(np.maximum(df["annual_inc"].to_numpy(dtype=float), 1.0)),
                np.clip(df["dti"].to_numpy(dtype=float), 0.0, 60.0),
                np.clip(df["revol_util"].to_numpy(dtype=float), 0.0, 120.0),
                df["fico_range_high"].to_numpy(dtype=float),
                np.log1p(np.maximum(df["open_acc"].to_numpy(dtype=float), 0.0)),
                np.log1p(np.maximum(df["total_acc"].to_numpy(dtype=float), 0.0)),
            ]
        )

    def _group_and_id_features(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Build weighted term/grade grouping axes and optional ID time bins."""
        term = pd.to_numeric(df["term"], errors="coerce").to_numpy(dtype=float)
        term_60 = term == 60
        prime_grade = df["grade"].astype(str).isin(("A", "B")).to_numpy()
        axes = 10.0 * np.column_stack(
            [
                np.where(term_60, 1.0, -1.0),
                np.where(prime_grade, 1.0, -1.0),
            ]
        )

        if fit:
            if "id" in df.columns:
                id_values = df["id"].to_numpy(dtype=float)
                quantiles = np.linspace(0.0, 1.0, self.id_regimes + 1)[1:-1]
                self.id_edges_ = np.quantile(id_values, quantiles)
            else:
                self.id_edges_ = None

        if self.id_edges_ is None:
            id_one_hot = np.zeros((len(df), self.id_regimes), dtype=float)
        else:
            if "id" not in df.columns:
                raise ValueError(
                    "The ID feature must be provided when transforming data"
                )
            id_values = df["id"].to_numpy(dtype=float)
            bins = np.searchsorted(self.id_edges_, id_values, side="right")
            id_one_hot = (bins[:, None] == np.arange(self.id_regimes)[None, :]).astype(
                float
            )

        return np.hstack([axes, 0.5 * id_one_hot])

    def fit_transform_preprocessing(self, df: pd.DataFrame) -> np.ndarray:
        """Returns scaled feature matrix."""
        raw_numeric = self._numeric_block(df)
        self.numeric_features = list(range(raw_numeric.shape[1]))
        # 1. Standard Scale Numerical Columns
        self.mean_ = raw_numeric.mean(axis=0)
        self.std_ = raw_numeric.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        scaled = (raw_numeric - self.mean_) / self.std_

        # 2. One-Hot Encode Categorical Columns
        self.cat_categories_ = {}
        one_hot_cols = []
        for col in self.encoded_cat_features:
            col_vals = np.asarray(df[col].astype(str), dtype=str)
            unique_vals = np.sort(np.unique(col_vals.astype(str)))
            self.cat_categories_[col] = unique_vals
            one_hot = (col_vals.astype(str)[:, None] == unique_vals[None, :]).astype(
                float
            )
            one_hot_cols.append(one_hot)

        cluster_cat = [0.5 * block for block in one_hot_cols]
        cluster_base = np.hstack([scaled, *cluster_cat])
        cluster_extra = self._group_and_id_features(df, fit=True)
        return np.hstack([cluster_base, cluster_extra])

    def transform_preprocessing(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms unseen test data using previously fitted parameters."""
        X_num_scaled = (self._numeric_block(df) - self.mean_) / self.std_

        one_hot_cols = []
        for col in self.encoded_cat_features:
            col_vals = np.asarray(df[col].astype(str), dtype=str)
            unique_vals = self.cat_categories_[col]
            one_hot = (col_vals[:, None] == unique_vals[None, :]).astype(float)
            one_hot_cols.append(one_hot)

        cluster_cat = [0.5 * block for block in one_hot_cols]
        cluster_base = np.hstack([X_num_scaled, *cluster_cat])
        cluster_extra = self._group_and_id_features(df)
        return np.hstack([cluster_base, cluster_extra])

    def _model_feature_matrix(self, X: np.ndarray) -> np.ndarray:
        """Build the model matrix and retain the appended grouping features."""
        X = np.asarray(X, dtype=float)
        base_width = len(self.mean_) + sum(
            len(v) for v in self.cat_categories_.values()
        )
        extra_width = 2 + self.id_regimes
        expected_width = base_width + extra_width
        if X.ndim != 2 or X.shape[1] != expected_width:
            raise ValueError(
                f"Expected a clustering feature matrix with {expected_width} columns"
            )
        model_base = X[:, :base_width].copy()
        extra_start = base_width
        extra_features = X[:, extra_start:]
        return np.hstack([model_base, extra_features])

    def _risk_interaction_features(
        self, X_model: np.ndarray, include_id_grade: bool = False
    ) -> np.ndarray:
        """Create limited grade, term, and optional time interactions."""
        numeric_width = len(self.mean_)
        numeric = X_model[:, :numeric_width]
        category_blocks = {}
        category_start = numeric_width
        for col in self.encoded_cat_features:
            width = len(self.cat_categories_[col])
            category_blocks[col] = X_model[:, category_start : category_start + width]
            category_start += width

        grade = category_blocks["grade"]
        term = category_blocks["term"]
        term_values = np.asarray(self.cat_categories_["term"], dtype=str)
        term60_indices = np.flatnonzero(term_values == "60")
        term60 = (
            term[:, term60_indices[0] : term60_indices[0] + 1]
            if len(term60_indices)
            else np.zeros((len(X_model), 1), dtype=float)
        )
        risk_columns = (2, 3, 4)  # DTI, revolving utilization, and FICO.
        grade_risk = [
            grade[:, [grade_idx]] * numeric[:, [column_idx]]
            for grade_idx in range(grade.shape[1])
            for column_idx in risk_columns
        ]
        term_risk = [term60 * numeric[:, [column_idx]] for column_idx in (2, 3)]
        parts = [*grade_risk, *term_risk]

        if include_id_grade:
            base_width = category_start
            id_start = base_width + 2  # Skip the two grouping axes.
            id_bins = X_model[:, id_start : id_start + self.id_regimes]
            parts.extend(
                [
                    id_bins[:, [id_idx]] * grade[:, [grade_idx]]
                    for id_idx in range(id_bins.shape[1])
                    for grade_idx in range(grade.shape[1])
                ]
            )

        return np.hstack(parts)

    def _classification_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Append selected risk products and grade/term interactions."""
        X_model = self._model_feature_matrix(X)
        numeric = X_model[:, : len(self.mean_)]
        raw_numeric = numeric * self.std_ + self.mean_
        dti = np.clip(raw_numeric[:, 2], 0.0, None)
        fico_risk = np.clip(850.0 - raw_numeric[:, 4], 0.0, None) / 100.0
        fico_dti = fico_risk * (dti / 100.0)
        risk_products = np.column_stack(
            [
                numeric[:, 2] * numeric[:, 3],
                numeric[:, 2] ** 2,
                numeric[:, 3] ** 2,
                fico_dti,
            ]
        )
        derived = np.hstack(
            [
                risk_products,
                self._risk_interaction_features(X_model),
            ]
        )
        if fit:
            self.classification_feature_mean_ = derived.mean(axis=0)
            self.classification_feature_std_ = derived.std(axis=0)
            self.classification_feature_std_[self.classification_feature_std_ == 0] = (
                1.0
            )
        derived = (
            derived - self.classification_feature_mean_
        ) / self.classification_feature_std_
        return np.hstack([X_model, derived])

    # -------------------------------------------------------------------------
    # STAGE 2: Clustering
    # -------------------------------------------------------------------------
    def stage2_cluster_users(
        self, X: np.ndarray, n_clusters: int = 4, max_iter: int = 100
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Clustering algorithm to partition instances into k clusters."""
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty 2D array")
        rng = np.random.default_rng(self.random_state)
        n_samples = len(X)
        k = min(max(int(n_clusters), 1), n_samples)
        best_cost, best_labels, best_centers = np.inf, None, None
        for _ in range(3):
            chosen = [int(rng.integers(n_samples))]
            nearest_sq = np.sum((X - X[chosen[0]]) ** 2, axis=1)
            for _ in range(1, k):
                weights = nearest_sq / nearest_sq.sum() if nearest_sq.sum() else None
                nxt = int(rng.choice(n_samples, p=weights))
                chosen.append(nxt)
                nearest_sq = np.minimum(nearest_sq, np.sum((X - X[nxt]) ** 2, axis=1))
            centers = X[chosen].copy()
            labels = np.zeros(n_samples, dtype=int)
            for _ in range(max_iter):
                dist_sq = (
                    np.sum(X * X, axis=1)[:, None]
                    + np.sum(centers * centers, axis=1)[None, :]
                    - 2 * X @ centers.T
                )
                updated = dist_sq.argmin(axis=1)
                if np.array_equal(updated, labels):
                    break
                labels = updated
                for c in range(k):
                    members = X[labels == c]
                    if len(members):
                        centers[c] = members.mean(axis=0)
                    else:
                        centers[c] = X[int(np.argmax(dist_sq.min(axis=1)))]
            cost = float(np.sum((X - centers[labels]) ** 2))
            if cost < best_cost:
                best_cost, best_labels, best_centers = (
                    cost,
                    labels.copy(),
                    centers.copy(),
                )
        self.centroids_ = best_centers
        return best_labels, best_centers

    # -------------------------------------------------------------------------
    # STAGE 3: Classification
    # -------------------------------------------------------------------------
    def stage3_train_classifier(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.01,
        epochs: int = 150,
        batch_size: int = 1024,
        l2: float = 1e-5,
    ):
        """Train regularized logistic regression with mini-batch Adam."""
        y = np.asarray(y, dtype=float).reshape(-1)
        if len(y) != len(X) or len(y) == 0:
            raise ValueError("X and y must have the same non-zero number of rows")
        l2 = float(l2)
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        X_model = self._classification_features(X, fit=True)
        n_samples, n_features = X_model.shape
        rng = np.random.default_rng(self.random_state)
        self.log_reg_weights = np.zeros(n_features, dtype=float)
        prevalence = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        self.log_reg_bias = float(np.log(prevalence / (1 - prevalence)))
        penalty = l2

        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        m_w = np.zeros(n_features, dtype=float)
        v_w = np.zeros(n_features, dtype=float)
        m_b = 0.0
        v_b = 0.0
        step_number = 0
        for _ in range(epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = order[start : start + batch_size]
                xb, yb = X_model[idx], y[idx]
                score = np.clip(xb @ self.log_reg_weights + self.log_reg_bias, -35, 35)
                prob = 1 / (1 + np.exp(-score))
                err = prob - yb
                grad_w = xb.T @ err / len(idx) + penalty * self.log_reg_weights
                grad_b = float(err.mean())
                step_number += 1

                m_w = beta1 * m_w + (1 - beta1) * grad_w
                v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
                m_b = beta1 * m_b + (1 - beta1) * grad_b
                v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
                corrected_m_w = m_w / (1 - beta1**step_number)
                corrected_v_w = v_w / (1 - beta2**step_number)
                corrected_m_b = m_b / (1 - beta1**step_number)
                corrected_v_b = v_b / (1 - beta2**step_number)

                self.log_reg_weights -= (
                    lr * corrected_m_w / (np.sqrt(corrected_v_w) + epsilon)
                )
                self.log_reg_bias -= (
                    lr * corrected_m_b / (np.sqrt(corrected_v_b) + epsilon)
                )

        return self

    def _predict_default_probability(self, X: np.ndarray) -> np.ndarray:
        X_model = self._classification_features(X)
        score = np.clip(X_model @ self.log_reg_weights + self.log_reg_bias, -35, 35)
        return 1 / (1 + np.exp(-score))

    def stage3_predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns default probabilities for scoring."""
        if self.log_reg_weights is None:
            raise RuntimeError("Train the classifier before predicting probabilities")
        return self._predict_default_probability(X)

    def stage3_predict_default(self, X: np.ndarray) -> np.ndarray:
        """Predicts binary classification output (0 = Paid, 1 = Default)."""
        return (self.stage3_predict_proba(X) >= self.threshold_).astype(int)

    # -------------------------------------------------------------------------
    # STAGE 4: Regression
    # -------------------------------------------------------------------------
    def _regression_features(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Append credit-derived features and selected pricing interactions."""
        X = self._model_feature_matrix(X)
        raw_num = X[:, : len(self.mean_)] * self.std_ + self.mean_
        loan = np.exp(np.clip(raw_num[:, 0], -700, 700))
        income = np.exp(np.clip(raw_num[:, 1], -700, 700))
        dti = raw_num[:, 2]
        util = raw_num[:, 3]
        derived = np.column_stack(
            [
                (dti / 100.0) * (util / 100.0),
                np.divide(
                    loan, income, out=np.full_like(loan, np.nan), where=income != 0
                ),
                (util / 100.0) ** 2,
                (dti / 100.0) ** 2,
            ]
        )
        interactions = self._risk_interaction_features(X, include_id_grade=True)
        derived = np.hstack([derived, interactions])
        if fit:
            self.regression_feature_impute_ = np.nanmedian(derived, axis=0)
            self.regression_feature_impute_ = np.where(
                np.isfinite(self.regression_feature_impute_),
                self.regression_feature_impute_,
                0.0,
            )
            missing = ~np.isfinite(derived)
            if missing.any():
                derived[missing] = np.broadcast_to(
                    self.regression_feature_impute_, derived.shape
                )[missing]
            self.regression_feature_mean_ = derived.mean(axis=0)
            self.regression_feature_std_ = derived.std(axis=0)
            self.regression_feature_std_[self.regression_feature_std_ == 0] = 1.0
        else:
            missing = ~np.isfinite(derived)
            if missing.any():
                derived[missing] = np.broadcast_to(
                    self.regression_feature_impute_, derived.shape
                )[missing]
        derived = (
            derived - self.regression_feature_mean_
        ) / self.regression_feature_std_
        return np.hstack([np.asarray(X, dtype=float), derived])

    def stage4_train_regressor(
        self, X: np.ndarray, y: np.ndarray, alpha: float = 100.0
    ):
        """Fit closed-form Ridge Regression to non-default loan rates."""
        X = self._regression_features(X, fit=True)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or len(y) == 0:
            raise ValueError("X and y must contain the same non-zero number of rows")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("Ridge training data must contain only finite values")

        self.regression_mean_ = X.mean(axis=0)
        self.regression_y_mean_ = float(y.mean())
        centered_x = X - self.regression_mean_
        centered_y = y - self.regression_y_mean_
        alpha = float(alpha)
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        gram = centered_x.T @ centered_x
        rhs = centered_x.T @ centered_y
        try:
            self.ridge_weights = np.linalg.solve(
                gram + alpha * np.eye(gram.shape[0]), rhs
            )
        except np.linalg.LinAlgError:
            self.ridge_weights = np.linalg.lstsq(
                gram + alpha * np.eye(gram.shape[0]), rhs, rcond=None
            )[0]
        self.ridge_bias = self.regression_y_mean_ - float(
            self.regression_mean_ @ self.ridge_weights
        )
        self.ridge_alpha_ = alpha
        self.rate_range_ = (float(y.min()), float(y.max()))
        return self

    def stage4_predict_interest_rate(self, X: np.ndarray) -> np.ndarray:
        """Predicts continuous interest rates."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D feature matrix")
        if self.ridge_weights is None:
            raise ValueError("Train the regression model before predicting")

        regression_width = len(self.ridge_weights)
        if X.shape[1] == regression_width:
            regression_x = X
        else:
            categorical_width = sum(len(v) for v in self.cat_categories_.values())
            base_width = len(self.mean_) + categorical_width + 2 + self.id_regimes
            if X.shape[1] != base_width:
                raise ValueError(
                    f"X has {X.shape[1]} columns; expected either the base width "
                    f"({base_width}) or regression width ({regression_width})"
                )
            regression_x = self._regression_features(X)

        prediction = regression_x @ self.ridge_weights + self.ridge_bias
        return np.clip(prediction, *self.rate_range_)

    # -------------------------------------------------------------------------
    # Full Pipeline Execution Method
    # -------------------------------------------------------------------------
    def run_full_pipeline(
        self, df_raw: pd.DataFrame, contamination: float = 0.05, n_clusters: int = 4
    ) -> Dict[str, Any]:
        """Runs stages 1 through 4 sequentially on raw input data."""
        # Stage 1: Anomaly Detection
        df_clean, clean_mask = self.stage1_detect_anomalies(
            df_raw, contamination=contamination
        )

        # Preprocessing Matrix Construction
        X_transformed = self.fit_transform_preprocessing(df_clean)

        # Stage 2: Clustering
        cluster_labels, centroids = self.stage2_cluster_users(
            X_transformed, n_clusters=n_clusters
        )

        # Stage 3: Classification
        y_class = df_clean["is_default"].values
        self.stage3_train_classifier(X_transformed, y_class)
        pred_defaults = self.stage3_predict_default(X_transformed)

        # Stage 4: Regression (Trained on Non-Default Loans)
        non_default_mask = df_clean["is_default"] == 0
        X_reg = X_transformed[non_default_mask]
        y_reg = df_clean.loc[non_default_mask, "int_rate"].values

        self.stage4_train_regressor(X_reg, y_reg)
        pred_int_rates = self.stage4_predict_interest_rate(X_transformed)

        return {
            "df_clean": df_clean,
            "clean_mask": clean_mask,
            "X_transformed": X_transformed,
            "cluster_labels": cluster_labels,
            "centroids": centroids,
            "pred_defaults": pred_defaults,
            "pred_int_rates": pred_int_rates,
        }
