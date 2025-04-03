import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os


def train_classifier(features_df, test_size=0.2, random_state=42):

    #check if the df already has train/test split information
    if 'split' in features_df.columns:
        #use predefined splits
        train_df = features_df[features_df['split'] == 'train']
        test_df = features_df[features_df['split'] == 'test']

        #get feature columns
        feature_cols = [col for col in features_df.columns
                        if col not in ['label', 'dataset', 'split']]

        #prepare training data
        X_train = train_df[feature_cols]
        y_train = train_df['label']

        #prepare testing data
        X_test = test_df[feature_cols]
        y_test = test_df['label']
    else:
        #get feature columns
        feature_cols = [col for col in features_df.columns if col != 'label']

        #prepare data
        X = features_df[feature_cols]
        y = features_df['label']

        #split data into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

    #train logistic reg model
    model = LogisticRegression(random_state=random_state, max_iter=1000)
    model.fit(X_train, y_train)

    # predict
    y_pred = model.predict(X_test)

    #calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    #generate classification report
    report = classification_report(y_test, y_pred, output_dict=True)

    #give results
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    #create confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    #plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=model.classes_, yticklabels=model.classes_)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.show()

    return model, accuracy, report


def save_model(model, model_path):

    #create directory
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    #save model
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path):

    #load model
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def evaluate_feature_importance(model, feature_names):

    #get feature importance (coefficients for log reg)
    importance = np.abs(model.coef_[0])

    #create df with feature names and importance
    feature_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    })

    #sort by importance
    feature_importance = feature_importance.sort_values('Importance', ascending=False)

    #plot feature importance
    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=feature_importance.head(20))
    plt.title('Top 20 Feature Importance')
    plt.tight_layout()
    plt.show()

    return feature_importance


def predict_activity(model, features):

    #predict
    if isinstance(features, pd.DataFrame):
        #if features is a df, use it directly
        prediction = model.predict(features)
        probability = model.predict_proba(features)
    else:
        #if features is a vector, reshape it
        prediction = model.predict(features.reshape(1, -1))
        probability = model.predict_proba(features.reshape(1, -1))

    #get predicted label and probability
    label = prediction[0]
    prob = np.max(probability[0])

    return label, prob


#main execution
if __name__ == "__main__":

    print("Classification Module")

    #load features
    features_csv = './normalized_features.csv'

    if os.path.exists(features_csv):
        features_df = pd.read_csv(features_csv)

        #train classifier
        model, accuracy, report = train_classifier(features_df)

        #save model
        save_model(model, './model/activity_classifier.pkl')

        #evaluate feature importance
        feature_cols = [col for col in features_df.columns
                        if col not in ['label', 'dataset', 'split']]
        feature_importance = evaluate_feature_importance(model, feature_cols)

        #print top 10 features
        print("\nTop 10 Important Features:")
        print(feature_importance.head(10))
    else:
        print(f"Features file not found: {features_csv}")
        print("Run feature extraction first to generate features.")
