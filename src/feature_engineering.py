from imblearn.over_sampling import SMOTE

def apply_smote(X_train, y_train):
    smote = SMOTE()

    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return X_resampled, y_resampled

