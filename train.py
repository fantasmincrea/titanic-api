"""ROL: Data Scientist — limpia los datos, entrena y guarda el modelo."""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
LOCAL_CSV = "train.csv"          # si subes el train.csv de Kaggle, se usa este archivo
MODEL_PATH = "titanic_model.joblib"

NUM = ["Age", "SibSp", "Parch", "Fare"]
CAT = ["Pclass", "Sex", "Embarked"]
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]


def load_data() -> pd.DataFrame:
    path = LOCAL_CSV if os.path.exists(LOCAL_CSV) else DATA_URL
    return pd.read_csv(path)


def build_pipeline() -> Pipeline:
    # El preprocesamiento va DENTRO del Pipeline: así la API aplica exactamente lo mismo que el entrenamiento.
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))])


def train_and_save() -> dict:
    df = load_data()
    X, y = df[FEATURES].copy(), df["Survived"]
    X["Pclass"] = X["Pclass"].astype(str)          # Pclass se trata como categoría
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = build_pipeline().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "accuracy": round(accuracy_score(y_te, pred), 3),
        "precision": round(precision_score(y_te, pred), 3),
        "recall": round(recall_score(y_te, pred), 3),
    }
    joblib.dump(model, MODEL_PATH)
    print("Modelo guardado en", MODEL_PATH, "| métricas en test:", metrics)
    return metrics


if __name__ == "__main__":
    train_and_save()
