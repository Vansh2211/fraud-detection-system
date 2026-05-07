from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from src.data_preprocessing import load_data, preprocess
from src.feature_engineering import apply_smote
import joblib


def train():
    df = load_data("/Users/suryaprkakash/Desktop/fraud-detection/data/creditcard_dataset.csv")

    X_train, X_test, y_train, y_test = preprocess(df)

    X_train, y_train = apply_smote(X_train, y_train)

    model = RandomForestClassifier()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    joblib.dump(model, '/Users/suryaprkakash/Desktop/fraud-detection/models/model.pkl')

if __name__ == "__main__":
    train()