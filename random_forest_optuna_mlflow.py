import os
import tempfile
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Configuration MLflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")


# 2. Chargement et découpage des données prétraitées
def load_and_split_data(random_state = 42):
  X = pd.read_csv("X_Telco_customer.csv")
  y = pd.read_csv("Y_Telco_customer.csv")

  X_temp, X_test, y_temp, y_test = train_test_split(
      X, y, test_size=0.20, random_state=random_state, stratify=y
  )

  X_train, X_val, y_train, y_val = train_test_split(
      X_temp, y_temp, test_size=0.25, random_state=random_state, stratify=y_temp
  )

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_val_scaled = scaler.transform(X_val)
  X_test_scaled = scaler.transform(X_test)

  return (
      X_train_scaled,
      X_val_scaled,
      X_test_scaled,
      y_train.values,
      y_val.values,
      y_test.values,
      X_train,
      X_val,
      X_test,
  )


# 3. Génération de courbe ROC et matrice de confusion
def save_evaluation_artifacts(
    model, X_eval, y_eval, y_pred, y_proba, label: str, output_dir: str
):
  cm = confusion_matrix(y_eval, y_pred)
  fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
  disp_cm = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
  disp_cm.plot(ax=ax_cm, cmap="Blues", colorbar=False)
  ax_cm.set_title(f"Matrice de confusion - {label}")
  cm_path = os.path.join(output_dir, f"confusion_matrix_{label}.png")
  fig_cm.tight_layout()
  fig_cm.savefig(cm_path, dpi=150)
  plt.close(fig_cm)

  fpr, tpr, _ = roc_curve(y_eval, y_proba)
  auc_val = roc_auc_score(y_eval, y_proba)

  fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
  ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_val:.4f})", linewidth=2)
  ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
  ax_roc.set_xlabel("False Positive Rate")
  ax_roc.set_ylabel("True Positive Rate")
  ax_roc.set_title(f"Courbe ROC - {label}")
  ax_roc.legend(loc="lower right")
  roc_path = os.path.join(output_dir, f"roc_curve_{label}.png")
  fig_roc.tight_layout()
  fig_roc.savefig(roc_path, dpi=150)
  plt.close(fig_roc)

  return cm_path, roc_path


# 4. Fonction objectif Optuna + Child Runs MLflow
def create_objective(X_train, y_train, X_val, y_val):
  def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
        ),
        "random_state": 42,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}"):
      model = RandomForestClassifier(**params)
      model.fit(X_train, y_train)

      y_pred = model.predict(X_val)
      y_proba = model.predict_proba(X_val)[:, 1]

      metriques = {
          "accuracy": float(accuracy_score(y_val, y_pred)),
          "precision": float(
              precision_score(y_val, y_pred, zero_division=0)
          ),
          "recall": float(recall_score(y_val, y_pred, zero_division=0)),
          "f1_score": float(f1_score(y_val, y_pred, zero_division=0)),
          "roc_auc": float(roc_auc_score(y_val, y_proba)),
      }

      mlflow.log_params(params)
      mlflow.log_metrics(metriques)
      mlflow.sklearn.log_model(
          sk_model=model,
          name="model",
          skops_trusted_types=["sklearn.tree._tree.Tree"],
      )

      with tempfile.TemporaryDirectory() as tmp_dir:
        cm_path, roc_path = save_evaluation_artifacts(
            model=model,
            X_eval=X_val,
            y_eval=y_val,
            y_pred=y_pred,
            y_proba=y_proba,
            label=f"trial_{trial.number}",
            output_dir=tmp_dir,
        )
        mlflow.log_artifact(cm_path, artifact_path="plots")
        mlflow.log_artifact(roc_path, artifact_path="plots")

      return metriques["f1_score"]

  return objective


# 5. Parent Run + Study Optuna (30 trials)
if __name__ == "__main__":
  CSV_PATH = "cleaned_dataset.csv"
  REGISTERED_MODEL_NAME = "TelcoChurn_RandomForest"

  X_train, X_val, X_test, y_train, y_val, y_test, X_train_raw, X_val_raw, X_test_raw = load_and_split_data()

  with mlflow.start_run(run_name="study_RandomForest") as parent_run:
    study = optuna.create_study(
        study_name="study_RandomForest", direction="maximize"
    )
    objective = create_objective(X_train, y_train, X_val, y_val)
    study.optimize(objective, n_trials=30)

    best_params = study.best_params
    best_f1 = study.best_value
    best_trial_num = study.best_trial.number
    mlflow.log_param("best_trial_number", best_trial_num)
    print(f"Meilleur trial               : trial_{best_trial_num}")

    mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
    mlflow.log_metric("best_val_f1_score", best_f1)

    print("=== Optimisation terminée ===")
    print(f"Meilleur F1-score (validation) : {best_f1:.4f}")
    print(f"Meilleurs hyperparamètres     : {best_params}")
    print(f"Parent Run ID                  : {parent_run.info.run_id}")

  # 6. Réentraînement sur Train + Val, évaluation sur Test & MLflow Registry
  X_train_val_raw = pd.concat([X_train_raw, X_val_raw], axis=0)
  y_train_val = np.concatenate([y_train, y_val], axis=0)

  final_scaler = StandardScaler()
  X_train_val_scaled = final_scaler.fit_transform(X_train_val_raw)
  X_test_final_scaled = final_scaler.transform(X_test_raw)

  final_params = {
      **best_params,
      "random_state": 42,
  }

  with mlflow.start_run(run_name="final_RandomForest_test_eval") as final_run:
    final_model = RandomForestClassifier(**final_params)
    final_model.fit(X_train_val_scaled, y_train_val)

    y_test_pred = final_model.predict(X_test_final_scaled)
    y_test_proba = final_model.predict_proba(X_test_final_scaled)[:, 1]

    test_metrics = {
        "test_accuracy": float(accuracy_score(y_test, y_test_pred)),
        "test_precision": float(
            precision_score(y_test, y_test_pred, zero_division=0)
        ),
        "test_recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "test_f1_score": float(
            f1_score(y_test, y_test_pred, zero_division=0)
        ),
        "test_roc_auc": float(roc_auc_score(y_test, y_test_proba)),
    }

    mlflow.log_params(final_params)
    mlflow.log_metrics(test_metrics)

    with tempfile.TemporaryDirectory() as tmp_dir:
      cm_test_path, roc_test_path = save_evaluation_artifacts(
          model=final_model,
          X_eval=X_test_final_scaled,
          y_eval=y_test,
          y_pred=y_test_pred,
          y_proba=y_test_proba,
          label="test_set",
          output_dir=tmp_dir,
      )
      mlflow.log_artifact(cm_test_path, artifact_path="plots")
      mlflow.log_artifact(roc_test_path, artifact_path="plots")

    mlflow.sklearn.log_model(
        sk_model=final_model,
        name="model",
        skops_trusted_types=["sklearn.tree._tree.Tree"],
        registered_model_name=REGISTERED_MODEL_NAME,
    )

    print("\n=== Évaluation finale sur Test & Registry ===")
    for k, v in test_metrics.items():
      print(f"{k:16s} : {v:.4f}")
    print(f"Modèle enregistré sous       : {REGISTERED_MODEL_NAME}")
    print(f"Final Run ID                   : {final_run.info.run_id}")
 