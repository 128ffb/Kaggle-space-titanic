import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Load data
train = pd.read_csv(r'D:\Users\Documents\Python\spaceship-titanic\train.csv')
test = pd.read_csv(r'D:\Users\Documents\Python\spaceship-titanic\test.csv')

# Store test PassengerId for submission
test_ids = test['PassengerId'].copy()

def feature_engineering(df):
    """Create and engineer features"""
    df = df.copy()
    
    # Split Cabin into Deck, Num, Side
    df[['Deck', 'Num', 'Side']] = df['Cabin'].str.split('/', expand=True)
    df['Num'] = pd.to_numeric(df['Num'], errors='coerce')
    
    # Extract Group and Individual from PassengerId
    df[['Group', 'Individual']] = df['PassengerId'].str.split('_', expand=True)
    df['Group'] = df['Group'].astype(int)
    df['Individual'] = df['Individual'].astype(int)
    
    # Family size (people in same group)
    group_size = df.groupby('Group').size()
    df['FamilySize'] = df['Group'].map(group_size)
    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    # Total spending
    spending_cols = ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    df['TotalSpending'] = df[spending_cols].sum(axis=1)
    df['NoSpending'] = (df['TotalSpending'] == 0).astype(int)
    
    # Age groups
    df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 12, 18, 25, 35, 50, 100], 
                            labels=['Child', 'Teen', 'YoungAdult', 'Adult', 'MiddleAge', 'Senior'])
    
    # Luxury features
    df['LuxurySpender'] = (df['TotalSpending'] > df['TotalSpending'].quantile(0.75)).astype(int)
    
    return df

# Apply feature engineering
train = feature_engineering(train)
test = feature_engineering(test)

# Target variable
y = train['Transported'].astype(int)

# Features to use
numeric_features = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 
                   'Num', 'FamilySize', 'TotalSpending', 'IsAlone', 'NoSpending', 
                   'Individual', 'LuxurySpender']
categorical_features = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side', 'AgeGroup']

def prepare_features(df, numeric_features, categorical_features):
    """Prepare features with imputation and encoding"""
    X = pd.DataFrame()
    
    # Numeric features - fill with median
    for col in numeric_features:
        if col in df.columns:
            X[col] = df[col].fillna(df[col].median())
    
    # Categorical features - fill with mode and encode
    for col in categorical_features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else 'Unknown')
            # One-hot encode
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
            X = pd.concat([X, dummies], axis=1)
    
    return X

X_train = prepare_features(train, numeric_features, categorical_features)
X_test = prepare_features(test, numeric_features, categorical_features)

# Ensure test has same columns as train
missing_cols = set(X_train.columns) - set(X_test.columns)
for col in missing_cols:
    X_test[col] = 0
X_test = X_test[X_train.columns]

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models and ensemble
print("Training models...")

# Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=10, 
                            random_state=42, n_jobs=-1)
rf.fit(X_train_scaled, y)
rf_pred = rf.predict(X_test_scaled)

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=150, max_depth=5, learning_rate=0.1, 
                                random_state=42)
gb.fit(X_train_scaled, y)
gb_pred = gb.predict(X_test_scaled)

# Logistic Regression
lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_scaled, y)
lr_pred = lr.predict(X_test_scaled)

# Ensemble - majority voting
ensemble_pred = np.round((rf_pred + gb_pred + lr_pred) / 3).astype(int)

# Cross-validation scores
print(f"Random Forest CV Score: {cross_val_score(rf, X_train_scaled, y, cv=5).mean():.4f}")
print(f"Gradient Boosting CV Score: {cross_val_score(gb, X_train_scaled, y, cv=5).mean():.4f}")
print(f"Logistic Regression CV Score: {cross_val_score(lr, X_train_scaled, y, cv=5).mean():.4f}")

# Create submission
submission = pd.DataFrame({
    'PassengerId': test_ids,
    'Transported': ensemble_pred.astype(bool)
})

submission.to_csv('submission.csv', index=False)
print("\nSubmission file created: submission.csv")
print(f"Predictions: {ensemble_pred.sum()} transported, {len(ensemble_pred) - ensemble_pred.sum()} not transported")
print("\nTop 5 rows of submission:")
print(submission.head())