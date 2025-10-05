# -----------------------------
# NASA Exoplanet Classifier (Complete Pipeline)
# -----------------------------

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')
class ExoplanetClassifier:
    def __init__(self):
        self.model = None
        self.feature_names = None

    # -----------------------------
    # TRAINING PART
    # -----------------------------
    def train(self, csv_files):
        """Train the model on multiple CSV files"""
        print("🚀 Starting Exoplanet Classifier Training...")
        
        # 1. Load data
        data = self.load_and_combine_data(csv_files)

        # 2. Preprocess
        data = self.preprocess_data(data)

        # 3. Select features
        numeric_features = self.select_features(data)
        X = data[numeric_features]
        y = data['is_exoplanet']

        # 4. Handle missing values
        X = self.handle_missing_values(X)

        # Store feature names for predictions
        self.feature_names = X.columns.tolist()

        # 5. Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print(f"📊 Training set: {X_train.shape[0]} samples")
        print(f"📊 Test set: {X_test.shape[0]} samples")

        # 6. Train model
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )

        print("🔄 Training model...")
        self.model.fit(X_train, y_train)
        print("✅ Model trained successfully!")

        # 7. Evaluate
        accuracy = self.evaluate_model(X_test, y_test)

        # 8. Save everything
        self.save_model("exoplanet_classifier.pkl")

        return accuracy

    def load_and_combine_data(self, csv_files):
        """Load multiple CSV files"""
        dfs = []
        for file in csv_files:
            try:
                df = pd.read_csv(file, comment='#', low_memory=False)
                print(f"✅ Loaded {file}: {len(df)} rows")
                dfs.append(df)
            except FileNotFoundError:
                print(f"❌ File {file} not found. Skipping.")

        if not dfs:
            raise ValueError("No data loaded!")

        data = pd.concat(dfs, ignore_index=True)
        print(f"✅ Combined {len(dfs)} files, total: {len(data)} rows")
        return data

    def preprocess_data(self, data):
        """Clean and preprocess data"""
        if 'disposition' not in data.columns:
            raise ValueError("❌ 'disposition' column not found!")

        data = data.dropna(subset=['disposition']).copy()
        data['is_exoplanet'] = data['disposition'].apply(
            lambda x: 1 if str(x).strip().upper() == 'CONFIRMED' else 0
        )

        print(f"✅ Target distribution: {data['is_exoplanet'].value_counts().to_dict()}")
        return data

    def select_features(self, data):
        """Select numeric features"""
        numeric_features = data.select_dtypes(include=[np.number]).columns.tolist()
        if 'is_exoplanet' in numeric_features:
            numeric_features.remove('is_exoplanet')

        # Remove zero variance features
        numeric_features = [f for f in numeric_features if data[f].nunique() > 1]
        print(f"✅ Using {len(numeric_features)} features")
        return numeric_features

    def handle_missing_values(self, X):
        """Handle missing values"""
        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].median() if X[col].dtype in [np.float64, np.int64] else 0)
        return X

    def evaluate_model(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n🎯 Accuracy: {accuracy:.4f}")
        print(f"\n📊 Classification Report:\n{classification_report(y_test, y_pred)}")

        # Feature importance
        importances = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\n🔝 Top 10 Features:")
        print(importances.head(10).to_string(index=False))

        return accuracy

    def save_model(self, filename):
        """Save model and metadata"""
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'model_class': self
        }
        joblib.dump(model_data, filename)
        print(f"💾 Model saved as '{filename}'")

    # -----------------------------
    # PREDICTION PART
    # -----------------------------
    def predict(self, input_data):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("❌ Model not trained! Call train() first.")

        # Convert input to DataFrame
        if isinstance(input_data, dict):
            df = pd.DataFrame([input_data])
        else:
            df = input_data.copy()

        # Ensure all training features are present
        for feature in self.feature_names:
            if feature not in df.columns:
                df[feature] = 0  # Add missing features with default value

        # Select only the features used in training
        df = df[self.feature_names]

        # Handle missing values
        df = self.handle_missing_values(df)

        # Make prediction
        prediction = self.model.predict(df)[0]
        probability = self.model.predict_proba(df)[0]

        return {
            'prediction': 'EXOPLANET' if prediction == 1 else 'NOT_EXOPLANET',
            'confidence': float(probability[prediction]),
            'probabilities': {
                'exoplanet': float(probability[1]),
                'not_exoplanet': float(probability[0])
            }
        }

    @classmethod
    def load_model(cls, filename):
        """Load trained model"""
        model_data = joblib.load(filename)
        classifier = cls()
        classifier.model = model_data['model']
        classifier.feature_names = model_data['feature_names']
        print(f"✅ Model loaded from '{filename}'")
        return classifier

# -----------------------------
# USAGE EXAMPLES
# -----------------------------
def main():
    # CHOOSE ONE OPTION:
    
    # OPTION 1: Train new model
    print("🎯 OPTION 1: Training new model...")
    classifier = ExoplanetClassifier()
    csv_files = ["kepller.csv", "cumulative.csv", "toi.csv"]  # Your files
    accuracy = classifier.train(csv_files)
    
    # Test prediction immediately after training
    sample_data = {
        'sy_pnum': 1.0,
        'pl_orbper': 365.25,
        'pl_rade': 1.0,
        'st_teff': 5778.0
        # Add other features as needed
    }
    
    result = classifier.predict(sample_data)
    print(f"\n🔭 Sample Prediction: {result}")
    
    # OPTION 2: Load existing model and predict
    print("\n🎯 OPTION 2: Loading existing model...")
    loaded_classifier = ExoplanetClassifier.load_model("exoplanet_classifier.pkl")
    
    # Make predictions with loaded model
    result2 = loaded_classifier.predict(sample_data)
    print(f"🔭 Prediction with loaded model: {result2}")

if __name__ == "__main__":
    main()