import pickle

from data_ingestion import load_data
from preprocessing import preprocess_data, feature_engineering, encoders
from train_model import train_model
from evaluate import evaluate_model


def run_pipeline():

    print("Loading data...")
    train_df, test_df = load_data()

    print("Feature engineering...")
    train_df = feature_engineering(train_df)
    test_df = feature_engineering(test_df)

    print("Preprocessing data...")
    X, y, feature_columns = preprocess_data(train_df)

    print("Training model...")
    model, X_val, y_val = train_model(X, y)

    print("Evaluating model...")
    evaluate_model(model, X_val, y_val)

    print("Saving model...")

    pickle.dump(model, open("model.pkl", "wb"))
    pickle.dump(feature_columns, open("preprocessor.pkl", "wb"))
    pickle.dump(encoders, open("encoders.pkl", "wb"))

    print("Pipeline finished successfully!")


if __name__ == "__main__":
    run_pipeline()