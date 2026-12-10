import os
import tempfile
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.linear_model import LogisticRegression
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
def load_and_split_data( random_state = 42):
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
    model, X_val, y_val, y_pred, y_proba, trial_num: int, output_dir: str
):
  cm = confusion_matrix(y_val, y_pred)
  fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
  disp_cm = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No", "Yes"])
  disp_cm.plot(ax=ax_cm, cmap="Blues", colorbar=False)
  ax_cm.set_title(f"Matrice de confusion - Trial {trial_num}")
  cm_path = os.path.join(output_dir, f"confusion_matrix_trial_{trial_num}.png")
  fig_cm.tight_layout()
  fig_cm.savefig(cm_path, dpi=150)
  plt.close(fig_cm)

  fpr, tpr, _ = roc_curve(y_val, y_proba)
  auc_val = roc_auc_score(y_val, y_proba)

  fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
  ax_roc.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_val:.4f})", linewidth=2)
  ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
  ax_roc.set_xlabel("False Positive Rate")
  ax_roc.set_ylabel("True Positive Rate")
  ax_roc.set_title(f"Courbe ROC - Trial {trial_num}")
  ax_roc.legend(loc="lower right")
  roc_path = os.path.join(output_dir, f"roc_curve_trial_{trial_num}.png")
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
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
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
      mlflow.sklearn.log_model(sk_model=model, artifact_path="model", skops_trusted_types=["sklearn.tree._tree.Tree"])

      with tempfile.TemporaryDirectory() as tmp_dir:
        cm_path, roc_path = save_evaluation_artifacts(
            model=model,
            X_val=X_val,
            y_val=y_val,
            y_pred=y_pred,
            y_proba=y_proba,
            trial_num=trial.number,
            output_dir=tmp_dir,
        )
        mlflow.log_artifact(cm_path, artifact_path="plots")
        mlflow.log_artifact(roc_path, artifact_path="plots")

      return metriques["f1_score"]

  return objective

# 5. Parent Run + Study Optuna (30 trials)

if __name__ == "__main__":
  

  X_train, X_val, X_test, y_train, y_val, y_test, _, _, _ = load_and_split_data(
      
  )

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
 