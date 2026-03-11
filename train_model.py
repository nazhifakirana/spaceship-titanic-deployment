import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score

RANDOM_STATE = 42


def objective(trial, X_train, y_train):

    C = trial.suggest_float("C", 0.001, 10, log=True)
    solver = trial.suggest_categorical("solver", ["lbfgs", "liblinear"])

    model = LogisticRegression(
        C=C,
        solver=solver,
        max_iter=2000
    )

    score = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    ).mean()

    return score


def train_model(X, y):

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    study = optuna.create_study(direction="maximize")

    study.optimize(
        lambda trial: objective(trial, X_train, y_train),
        n_trials=30
    )

    best_params = study.best_params

    best_model = LogisticRegression(
        **best_params,
        max_iter=2000
    )

    best_model.fit(X_train, y_train)

    return best_model, X_val, y_val