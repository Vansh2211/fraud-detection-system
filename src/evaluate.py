from sklearn.metrics import confusion_matrix, roc_auc_score
import joblib

def evaluate(X_test, y_test):

    model = joblib.load('models/model.pkl')
    y_pred = model.predict(X_test)

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("ROC AUC:", roc_auc_score(y_test, y_pred))
