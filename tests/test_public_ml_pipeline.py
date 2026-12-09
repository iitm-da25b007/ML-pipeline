import os
import sys
import json
import unittest
import numpy as np
import pandas as pd

# Add src/ to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(PROJECT_ROOT, "src")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ml_pipeline import CreditPipeline
from metrics import (
    DATA_DIR,
    compute_f1_score,
    compute_macro_f1,
    compute_rmse,
    compute_silhouette_score
)


class TestCreditMLPipelineCombined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """
        Trains student model once, tracks data filtering funnels across training and test datasets,
        computes evaluation metrics, and writes the consolidated report to results/pipeline_report.json.
        """
        cls.train_csv = os.path.join(DATA_DIR, "train_dataset.csv")
        cls.mask_npy = os.path.join(DATA_DIR, "train_anomaly_mask.npy")

        if not os.path.exists(cls.train_csv):
            raise FileNotFoundError(f"Training file '{cls.train_csv}' not found in '{DATA_DIR}'.")

        print("\n==================================================")
        print(" EXECUTING COMBINED ML PIPELINE & FUNNEL EVALUATION")
        print("==================================================")

        # ---------------------------------------------------------------------
        # Helper: Funnel Builder
        # ---------------------------------------------------------------------
        def build_funnel_dict(n_raw, n_clean, n_clustered, n_classified, n_reg_train):
            return {
                "stage_0_raw_input": {
                    "count": int(n_raw),
                    "pct_of_raw": 100.0,
                    "pct_stage_retained": 100.0
                },
                "stage_1_post_anomaly_clean": {
                    "count": int(n_clean),
                    "pct_of_raw": round((n_clean / n_raw) * 100.0, 2) if n_raw > 0 else 0.0,
                    "pct_stage_retained": round((n_clean / n_raw) * 100.0, 2) if n_raw > 0 else 0.0
                },
                "stage_2_clustered_users": {
                    "count": int(n_clustered),
                    "pct_of_raw": round((n_clustered / n_raw) * 100.0, 2) if n_raw > 0 else 0.0,
                    "pct_stage_retained": round((n_clustered / n_clean) * 100.0, 2) if n_clean > 0 else 0.0
                },
                "stage_3_classified_defaults": {
                    "count": int(n_classified),
                    "pct_of_raw": round((n_classified / n_raw) * 100.0, 2) if n_raw > 0 else 0.0,
                    "pct_stage_retained": round((n_classified / n_clustered) * 100.0, 2) if n_clustered > 0 else 0.0
                },
                "stage_4_regression_training_non_defaults": {
                    "count": int(n_reg_train),
                    "pct_of_raw": round((n_reg_train / n_raw) * 100.0, 2) if n_raw > 0 else 0.0,
                    "pct_stage_retained": round((n_reg_train / n_classified) * 100.0, 2) if n_classified > 0 else 0.0
                }
            }

        # ---------------------------------------------------------------------
        # 1. Train Set Execution & Funnel Calculation
        # ---------------------------------------------------------------------
        df_train = pd.read_csv(cls.train_csv)
        n_raw_train = len(df_train)

        cls.pipeline = CreditPipeline(random_state=42)
        cls.train_results = cls.pipeline.run_full_pipeline(df_train, contamination=0.05, n_clusters=4)

        df_clean_train = cls.train_results["df_clean"]
        n_clean_train = len(df_clean_train)
        n_clustered_train = len(cls.train_results["cluster_labels"])
        n_classified_train = len(cls.train_results["pred_defaults"])
        
        non_def_train_mask = df_clean_train["is_default"] == 0
        n_reg_train = int(np.sum(non_def_train_mask))

        gt_train_mask = np.load(cls.mask_npy) if os.path.exists(cls.mask_npy) else np.zeros(n_raw_train)
        pred_anomalies_train = (cls.train_results["clean_mask"] == 0).astype(int)

        cls.train_metrics = {
            "stage1_f1": float(compute_f1_score(gt_train_mask, pred_anomalies_train)),
            "stage2_silhouette": float(compute_silhouette_score(cls.train_results["X_transformed"], cls.train_results["cluster_labels"])),
            "stage2_clusters": int(len(np.unique(cls.train_results["cluster_labels"]))),
            "stage3_macro_f1": float(compute_macro_f1(df_clean_train["is_default"].values, cls.train_results["pred_defaults"])),
            "stage4_rmse": float(compute_rmse(df_clean_train.loc[non_def_train_mask, "int_rate"].values, cls.train_results["pred_int_rates"][non_def_train_mask]))
        }

        cls.train_funnel = build_funnel_dict(
            n_raw=n_raw_train,
            n_clean=n_clean_train,
            n_clustered=n_clustered_train,
            n_classified=n_classified_train,
            n_reg_train=n_reg_train
        )

        # ---------------------------------------------------------------------
        # 2. Test Set Execution & Funnel Calculation
        # ---------------------------------------------------------------------
        cls.test_metrics = {}
        cls.test_funnel = {}

        for b_num in [1, 2]:
            test_csv = os.path.join(DATA_DIR, f"test_dataset_batch_{b_num}.csv")
            mask_npy = os.path.join(DATA_DIR, f"test_anomaly_mask_batch_{b_num}.npy")

            if os.path.exists(test_csv) and os.path.exists(mask_npy):
                df_test = pd.read_csv(test_csv)
                n_raw_test = len(df_test)
                gt_mask = np.load(mask_npy)

                # Stage 1: Anomaly Detection
                df_clean_test, clean_mask = cls.pipeline.stage1_detect_anomalies(df_test, contamination=0.05)
                n_clean_test = len(df_clean_test)
                pred_anomalies = (clean_mask == 0).astype(int)

                # Stage 2: Feature Transformation & Clustering
                X_trans = cls.pipeline.transform_preprocessing(df_clean_test)
                cluster_labels, _ = cls.pipeline.stage2_cluster_users(X_trans, n_clusters=4)
                n_clustered_test = len(cluster_labels)

                # Stage 3: Classification
                pred_defaults = cls.pipeline.stage3_predict_default(X_trans)
                n_classified_test = len(pred_defaults)

                # Stage 4: Regression (Non-default subset)
                non_def_test_mask = df_clean_test["is_default"] == 0
                n_reg_test = int(np.sum(non_def_test_mask))
                pred_rates = cls.pipeline.stage4_predict_interest_rate(X_trans)[non_def_test_mask]

                cls.test_metrics[f"batch_{b_num}"] = {
                    "stage1_f1": float(compute_f1_score(gt_mask, pred_anomalies)),
                    "stage2_silhouette": float(compute_silhouette_score(X_trans, cluster_labels)),
                    "stage2_clusters": int(len(np.unique(cluster_labels))),
                    "stage3_macro_f1": float(compute_macro_f1(df_clean_test["is_default"].values, pred_defaults)),
                    "stage4_rmse": float(compute_rmse(df_clean_test.loc[non_def_test_mask, "int_rate"].values, pred_rates))
                }

                cls.test_funnel[f"batch_{b_num}"] = build_funnel_dict(
                    n_raw=n_raw_test,
                    n_clean=n_clean_test,
                    n_clustered=n_clustered_test,
                    n_classified=n_classified_test,
                    n_reg_train=n_reg_test
                )

        # Compute Test Averages
        if cls.test_metrics:
            b1_m, b2_m = cls.test_metrics.get("batch_1", {}), cls.test_metrics.get("batch_2", {})
            cls.test_metrics["average"] = {
                "stage1_f1": float((b1_m.get("stage1_f1", 0) + b2_m.get("stage1_f1", 0)) / 2.0),
                "stage2_silhouette": float((b1_m.get("stage2_silhouette", 0) + b2_m.get("stage2_silhouette", 0)) / 2.0),
                "stage3_macro_f1": float((b1_m.get("stage3_macro_f1", 0) + b2_m.get("stage3_macro_f1", 0)) / 2.0),
                "stage4_rmse": float((b1_m.get("stage4_rmse", 0) + b2_m.get("stage4_rmse", 0)) / 2.0)
            }

        # ---------------------------------------------------------------------
        # 3. Export Consolidated JSON Report
        # ---------------------------------------------------------------------
        os.makedirs(RESULTS_DIR, exist_ok=True)
        report_path = os.path.join(RESULTS_DIR, "pipeline_report.json")
        report_data = {
            "model_performance": {
                "train_metrics": cls.train_metrics,
                "test_metrics": cls.test_metrics
            },
            "data_filtering_funnel": {
                "train_funnel": cls.train_funnel,
                "test_funnels": cls.test_funnel
            }
        }
        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=4)

        print(f"✓ Metrics and Data Filtering Funnel exported to: {report_path}")

    # -------------------------------------------------------------------------
    # Test Assertions
    # -------------------------------------------------------------------------
    def test_01_stage1_anomaly_detection(self):
        """Verify Anomaly Detection F1-scores on train and test datasets."""
        train_f1 = self.train_metrics["stage1_f1"]
        test_avg_f1 = self.test_metrics["average"]["stage1_f1"]

        print(f"\n[STAGE 1 - ANOMALY DETECTION] Train F1: {train_f1:.4f} | Test Avg F1: {test_avg_f1:.4f}")
        self.assertGreaterEqual(train_f1, 0.20, msg="Train anomaly detection F1 fell below 0.20.")
        self.assertGreaterEqual(test_avg_f1, 0.20, msg="Test anomaly detection average F1 fell below 0.20.")

    def test_02_stage2_clustering(self):
        """Verify K-Means Clustering Silhouette Score on train and test datasets."""
        train_sil = self.train_metrics["stage2_silhouette"]
        test_avg_sil = self.test_metrics["average"]["stage2_silhouette"]
        train_clusters = self.train_metrics["stage2_clusters"]

        print(f"\n[STAGE 2 - CLUSTERING] Train Silhouette: {train_sil:.4f} | Test Avg Silhouette: {test_avg_sil:.4f}")
        self.assertGreaterEqual(train_clusters, 2, msg="Failed to form atleast 2 clusters on training set.")
        self.assertGreaterEqual(train_sil, 0.05, msg=f"Train Silhouette Score {train_sil:.4f} is below target 0.05.")
        self.assertGreaterEqual(test_avg_sil, 0.05, msg=f"Test Silhouette Score {test_avg_sil:.4f} is below target 0.05.")

    def test_03_stage3_classification(self):
        """Verify Default Classification Macro F1-scores on train and test datasets."""
        train_f1 = self.train_metrics["stage3_macro_f1"]
        test_avg_f1 = self.test_metrics["average"]["stage3_macro_f1"]

        print(f"\n[STAGE 3 - CLASSIFICATION] Train Macro F1: {train_f1:.4f} | Test Avg Macro F1: {test_avg_f1:.4f}")
        self.assertGreaterEqual(train_f1, 0.25, msg="Train classification Macro F1 fell below 0.25.")
        self.assertGreaterEqual(test_avg_f1, 0.25, msg="Test classification average Macro F1 fell below 0.25.")

    def test_04_stage4_regression(self):
        """Verify Interest Rate Regression RMSE on train and test datasets."""
        train_rmse = self.train_metrics["stage4_rmse"]
        test_avg_rmse = self.test_metrics["average"]["stage4_rmse"]

        print(f"\n[STAGE 4 - REGRESSION] Train RMSE: {train_rmse:.4f}% | Test Avg RMSE: {test_avg_rmse:.4f}%")
        self.assertLessEqual(train_rmse, 15.00, msg="Train regression RMSE exceeded 15.00%.")
        self.assertLessEqual(test_avg_rmse, 15.00, msg="Test regression average RMSE exceeded 15.00%.")

    def test_05_data_funnel_integrity(self):
        """Verify data funnel retention logic (e.g. Stage 1 drops ~5% anomalies)."""
        train_f = self.train_funnel
        s0_count = train_f["stage_0_raw_input"]["count"]
        s1_count = train_f["stage_1_post_anomaly_clean"]["count"]

        print(f"\n[DATA FUNNEL INTEGRITY] Raw Input: {s0_count} -> Cleaned: {s1_count} ({train_f['stage_1_post_anomaly_clean']['pct_of_raw']}%)")
        self.assertLess(s1_count, s0_count, msg="Stage 1 failed to filter out anomalies.")
        self.assertGreaterEqual(train_f["stage_1_post_anomaly_clean"]["pct_of_raw"], 90.0, msg="Too many rows dropped in Stage 1.")


if __name__ == "__main__":
    unittest.main(verbosity=2)