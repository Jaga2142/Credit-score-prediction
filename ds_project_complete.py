# -*- coding: utf-8 -*-
"""
Credit Score Classification Project - COMPLETE VERSION
Matching original implementation with all EDA analyses
5 Phases: Loading → Preprocessing → Complete EDA → Feature Engineering → Model Training
All plots saved as high-quality JPG images
"""

import warnings
warnings.filterwarnings("ignore")

# Core Libraries
import pandas as pd
import numpy as np
import re
import os
from scipy import stats

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# ML Libraries
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import xgboost as xgb

# Visualization Settings
plt.style.use('seaborn-v0_8')
sns.set_palette("viridis")
pd.set_option('display.max_columns', None)


# ====================================================================================================
# UTILITY FUNCTIONS
# ====================================================================================================

def setup_plot_directory(plot_dir='./credit_score_plots'):
    """Create directory for saving plots."""
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        print(f"\n📁 Created plot directory: {plot_dir}")
    else:
        print(f"\n📁 Using existing plot directory: {plot_dir}")
    return plot_dir


def save_plot(fig, filename, plot_dir, dpi=300):
    """Save matplotlib figure as JPG."""
    if not filename.endswith('.jpg'):
        filename = filename + '.jpg'
    full_path = os.path.join(plot_dir, filename)
    fig.savefig(full_path, format='jpg', dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Saved: {full_path}")
    return full_path


# ====================================================================================================
# PHASE 1: DATA LOADING AND INITIAL SPLIT
# ====================================================================================================

def phase1_load_and_split(file_path=None, environment='auto'):
    """
    Load dataset with Colab/Local support and perform stratified 80/20 split.
    """
    print("\n" + "="*80)
    print("PHASE 1: DATA LOADING AND INITIAL SPLIT")
    print("="*80)

    # Environment detection
    if environment == 'auto':
        try:
            import google.colab
            environment = 'colab'
            print("\n📍 Environment: Google Colab")
        except ImportError:
            environment = 'local'
            print("\n📍 Environment: Local Machine")

    # Load dataset based on environment
    if environment == 'colab':
        if file_path is None:
            from google.colab import files
            print("\nOpening file upload dialog...")
            uploaded = files.upload()
            file_path = list(uploaded.keys())[0]
        elif '/content/drive' in file_path:
            try:
                from google.colab import drive
                if not os.path.exists('/content/drive'):
                    drive.mount('/content/drive')
            except:
                pass
        df_full = pd.read_csv(file_path)
    else:
        if file_path is None:
            raise ValueError("file_path required for local environment")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        df_full = pd.read_csv(file_path)

    print(f"\n📊 Dataset: {df_full.shape[0]} rows × {df_full.shape[1]} columns")
    print(f"🔍 Duplicates: {df_full.duplicated().sum()}")

    # 80/20 Stratified Split
    df_train, df_test_with_target = train_test_split(
        df_full, test_size=0.2, stratify=df_full['Credit_Score'], random_state=42
    )

    actual = df_test_with_target['Credit_Score']
    df_test = df_test_with_target.drop('Credit_Score', axis=1)

    print(f"\n📦 Train: {df_train.shape}")
    print(f"📦 Test: {df_test.shape}")

    return df_train, df_test, actual


# ====================================================================================================
# PHASE 2: DATA PREPROCESSING (EXACTLY AS ORIGINAL)
# ====================================================================================================

def phase2_preprocess_data(df_train, df_test):
    """
    Complete preprocessing matching original implementation.
    """
    print("\n" + "="*80)
    print("PHASE 2: DATA PREPROCESSING AND CLEANING")
    print("="*80)

    # Drop non-predictive columns (only if present)
    print("\n[2.1] Dropping non-predictive columns...")
    drop_cols = ['ID', 'Customer_ID', 'Name', 'SSN', 'Month']
    existing_drop_train = [c for c in drop_cols if c in df_train.columns]
    existing_drop_test = [c for c in drop_cols if c in df_test.columns]
    if existing_drop_train:
        df_train.drop(columns=existing_drop_train, inplace=True)
    if existing_drop_test:
        df_test.drop(columns=existing_drop_test, inplace=True)

    # Replace '_' with NaN (do this per-DataFrame to avoid KeyErrors when columns differ)
    print("[2.2] Standardizing null placeholders...")
    for col in df_train.columns:
        df_train[col] = df_train[col].replace('_', np.nan)
    for col in df_test.columns:
        df_test[col] = df_test[col].replace('_', np.nan)

    # Convert numerical columns
    print("[2.3] Converting data types...")
    num_cols = [
        'Age', 'Annual_Income', 'Num_Bank_Accounts', 'Num_Credit_Card',
        'Interest_Rate', 'Num_of_Loan', 'Delay_from_due_date',
        'Num_of_Delayed_Payment', 'Changed_Credit_Limit', 'Num_Credit_Inquiries',
        'Outstanding_Debt', 'Credit_Utilization_Ratio', 'Total_EMI_per_month',
        'Amount_invested_monthly', 'Monthly_Balance'
    ]
    for col in num_cols:
        df_train[col] = pd.to_numeric(df_train[col], errors='coerce')
        df_test[col] = pd.to_numeric(df_test[col], errors='coerce')

    # Parse Credit_History_Age
    print("[2.4] Parsing Credit_History_Age...")
    def parse_credit_history(age_str):
        if pd.isna(age_str):
            return np.nan
        years = months = 0
        y_match = re.search(r'(\d+)\s*Years', str(age_str))
        m_match = re.search(r'(\d+)\s*Months', str(age_str))
        if y_match:
            years = int(y_match.group(1))
        if m_match:
            months = int(m_match.group(1))
        return (years * 12) + months

    # Parse Credit_History_Age if present, otherwise create column with NaNs
    if 'Credit_History_Age' in df_train.columns:
        df_train['Total_History_Months'] = df_train['Credit_History_Age'].apply(parse_credit_history)
        df_train.drop('Credit_History_Age', axis=1, inplace=True)
    else:
        df_train['Total_History_Months'] = np.nan

    if 'Credit_History_Age' in df_test.columns:
        df_test['Total_History_Months'] = df_test['Credit_History_Age'].apply(parse_credit_history)
        df_test.drop('Credit_History_Age', axis=1, inplace=True)
    else:
        df_test['Total_History_Months'] = np.nan

    # Parse Type_of_Loan (Multi-label binarization)
    print("[2.5] Multi-label binarization for Type_of_Loan...")
    def clean_and_split_loans(loan_str):
        if pd.isna(loan_str):
            return []
        cleaned = str(loan_str).replace(' and ', ', ').replace('_', ' ')
        return list(set([l.strip() for l in cleaned.split(',') if l.strip()]))

    # Multi-label binarization for Type_of_Loan (guard for missing column)
    if 'Type_of_Loan' in df_train.columns:
        df_train['Cleaned_Loan_Types'] = df_train['Type_of_Loan'].apply(clean_and_split_loans)
    else:
        df_train['Cleaned_Loan_Types'] = [[] for _ in range(len(df_train))]

    if 'Type_of_Loan' in df_test.columns:
        df_test['Cleaned_Loan_Types'] = df_test['Type_of_Loan'].apply(clean_and_split_loans)
    else:
        df_test['Cleaned_Loan_Types'] = [[] for _ in range(len(df_test))]

    all_loan_types = set()
    for ll in df_train['Cleaned_Loan_Types']:
        all_loan_types.update(ll)
    for ll in df_test['Cleaned_Loan_Types']:
        all_loan_types.update(ll)

    for loan_type in sorted(list(all_loan_types)):
        col_name = f'Has_{loan_type.replace(" ", "_")}'
        df_train[col_name] = df_train['Cleaned_Loan_Types'].apply(lambda x: 1 if loan_type in x else 0)
        df_test[col_name] = df_test['Cleaned_Loan_Types'].apply(lambda x: 1 if loan_type in x else 0)

    drop_train_cols = [c for c in ['Type_of_Loan', 'Cleaned_Loan_Types'] if c in df_train.columns]
    drop_test_cols = [c for c in ['Type_of_Loan', 'Cleaned_Loan_Types'] if c in df_test.columns]
    if drop_train_cols:
        df_train.drop(columns=drop_train_cols, inplace=True)
    if drop_test_cols:
        df_test.drop(columns=drop_test_cols, inplace=True)

    # Encode target
    print("[2.6] Encoding categorical features...")
    le = LabelEncoder()
    df_train['Credit_Score'] = le.fit_transform(df_train['Credit_Score'])

    # Ordinal encode Credit_Mix
    credit_mix_map = {'Bad': 0, 'Standard': 1, 'Good': 2}
    df_train['Credit_Mix'] = df_train['Credit_Mix'].map(credit_mix_map)
    df_test['Credit_Mix'] = df_test['Credit_Mix'].map(credit_mix_map)

    # Binary encode Payment_of_Min_Amount
    payment_map = {'No': 0, 'Yes': 1}
    df_train['Payment_of_Min_Amount'] = df_train['Payment_of_Min_Amount'].map(payment_map)
    df_test['Payment_of_Min_Amount'] = df_test['Payment_of_Min_Amount'].map(payment_map)

    # Handle junk values
    print("[2.7] Handling junk values...")
    # Handle junk values in Occupation and Payment_Behaviour if present
    junk_val = '_______'
    if 'Occupation' in df_train.columns:
        good_counts = df_train[df_train['Occupation'] != junk_val]['Occupation'].value_counts()
        if good_counts.sum() > 0:
            probabilities = good_counts / good_counts.sum()
            junk_idx_train = df_train[df_train['Occupation'] == junk_val].index
            if len(junk_idx_train) > 0:
                replacements = np.random.choice(probabilities.index, size=len(junk_idx_train), p=probabilities.values)
                df_train.loc[junk_idx_train, 'Occupation'] = replacements

            junk_idx_test = df_test[df_test['Occupation'] == junk_val].index if 'Occupation' in df_test.columns else []
            if len(junk_idx_test) > 0:
                replacements = np.random.choice(probabilities.index, size=len(junk_idx_test), p=probabilities.values)
                df_test.loc[junk_idx_test, 'Occupation'] = replacements

    if 'Payment_Behaviour' in df_train.columns:
        df_train['Payment_Behaviour'] = df_train['Payment_Behaviour'].replace('!@9#%8', np.nan)
    if 'Payment_Behaviour' in df_test.columns:
        df_test['Payment_Behaviour'] = df_test['Payment_Behaviour'].replace('!@9#%8', np.nan)

    # One-hot encode
    print("[2.8] One-hot encoding...")
    nominal_cols = ['Occupation', 'Payment_Behaviour']
    df_train_enc = pd.get_dummies(df_train, columns=nominal_cols, prefix=nominal_cols)
    df_test_enc = pd.get_dummies(df_test, columns=nominal_cols, prefix=nominal_cols)

    target_col = 'Credit_Score'
    train_cols = set(df_train_enc.columns) - {target_col}
    test_cols = set(df_test_enc.columns)

    for col in train_cols - test_cols:
        df_test_enc[col] = 0
    for col in test_cols - train_cols:
        df_train_enc[col] = 0

    ordered_cols = [col for col in df_train_enc.columns if col != target_col]
    df_test_enc = df_test_enc.reindex(columns=ordered_cols, fill_value=0)

    df_train = df_train_enc
    df_test = df_test_enc

    # Impute missing values
    print("[2.9] Imputing missing values...")
    df_train['Age'] = df_train['Age'].apply(lambda x: x if 0 <= x <= 100 else np.nan)
    df_test['Age'] = df_test['Age'].apply(lambda x: x if 0 <= x <= 100 else np.nan)

    num_to_impute = [
        'Age', 'Annual_Income', 'Monthly_Inhand_Salary', 'Num_of_Loan',
        'Num_of_Delayed_Payment', 'Num_Credit_Inquiries', 'Outstanding_Debt',
        'Changed_Credit_Limit', 'Amount_invested_monthly', 'Monthly_Balance',
        'Total_History_Months'
    ]

    for col in num_to_impute:
        if col in df_train.columns and df_train[col].isnull().any():
            median_val = df_train[col].median()
            df_train[col].fillna(median_val, inplace=True)
            if col in df_test.columns:
                df_test[col].fillna(median_val, inplace=True)

    cm_mode = df_train['Credit_Mix'].mode()[0]
    poma_mode = df_train['Payment_of_Min_Amount'].mode()[0]
    df_train['Credit_Mix'].fillna(cm_mode, inplace=True)
    df_test['Credit_Mix'].fillna(cm_mode, inplace=True)
    df_train['Payment_of_Min_Amount'].fillna(poma_mode, inplace=True)
    df_test['Payment_of_Min_Amount'].fillna(poma_mode, inplace=True)

    print(f"\nPreprocessing complete! Nulls: Train={df_train.isnull().sum().sum()}, Test={df_test.isnull().sum().sum()}")

    return df_train, df_test, le


# ====================================================================================================
# PHASE 3: COMPLETE EDA (MATCHING ORIGINAL WITH ALL ANALYSES)
# ====================================================================================================

def phase3_complete_eda(df_train, plot_dir='./credit_score_plots'):
    """
    Complete EDA matching original implementation with ALL analyses:
    - Target Distribution
    - Bivariate Analysis (Numerical vs Target) 
    - Bivariate Analysis (Categorical vs Target)
    - Correlation Heatmap
    - K-Means Clustering with PCA
    - LDA Visualization
    - ANOVA Test
    - Chi-Square Test
    """
    print("\n" + "="*80)
    print("PHASE 3: COMPLETE EXPLORATORY DATA ANALYSIS")
    print("="*80)

    credit_score_labels = {0: 'Poor', 1: 'Standard', 2: 'Good'}

    # 3.1: Target Distribution
    print("\n[3.1] Target Distribution...")
    cs_counts = df_train['Credit_Score'].value_counts().sort_index()
    cs_counts.index = cs_counts.index.map(credit_score_labels)

    fig = plt.figure(figsize=(10, 6))
    sns.barplot(x=cs_counts.index, y=cs_counts.values, palette='viridis')
    plt.title('Distribution of Credit Scores', fontsize=14, fontweight='bold')
    plt.xlabel('Credit Score Category')
    plt.ylabel('Count')
    for i, v in enumerate(cs_counts.values):
        plt.text(i, v + 100, str(v), ha='center', fontweight='bold')
    save_plot(fig, '01_credit_score_distribution', plot_dir)

    # 3.2: Bivariate Analysis - Numerical vs Target
    print("\n[3.2] Bivariate Analysis - Numerical Features...")
    df_plot = df_train.copy()
    df_plot['Credit_Score_Label'] = df_plot['Credit_Score'].map(credit_score_labels)

    num_features = ['Credit_Utilization_Ratio', 'Outstanding_Debt', 'Age', 
                    'Total_History_Months', 'Monthly_Inhand_Salary']

    for i, feature in enumerate(num_features, 2):
        fig = plt.figure(figsize=(10, 6))
        sns.boxplot(x='Credit_Score_Label', y=feature, data=df_plot, palette='viridis')
        plt.title(f'{feature} by Credit Score', fontsize=14, fontweight='bold')
        plt.xlabel('Credit Score')
        plt.ylabel(feature)
        save_plot(fig, f'0{i}_{feature}_boxplot', plot_dir)

    # 3.3: Bivariate Analysis - Categorical vs Target
    print("\n[3.3] Bivariate Analysis - Categorical Features...")
    credit_mix_labels = {0: 'Bad', 1: 'Standard', 2: 'Good'}
    df_plot['Credit_Mix_Label'] = df_plot['Credit_Mix'].map(credit_mix_labels)

    fig = plt.figure(figsize=(12, 7))
    sns.countplot(x='Credit_Mix_Label', hue='Credit_Score_Label', data=df_plot, palette='viridis')
    plt.title('Credit Mix vs Credit Score', fontsize=14, fontweight='bold')
    plt.xlabel('Credit Mix')
    plt.ylabel('Count')
    plt.legend(title='Credit Score')
    save_plot(fig, '07_credit_mix_analysis', plot_dir)

    # 3.4: Correlation Heatmap
    print("\n[3.4] Correlation Heatmap...")
    num_cols = df_train.select_dtypes(include=['float64', 'int64']).columns.tolist()
    exclude = [c for c in num_cols if c.startswith('Has_') or c.startswith('Occupation_') or 
               c.startswith('Payment_Behaviour_')]
    num_filtered = [c for c in num_cols if c not in exclude and c != 'Credit_Score']

    if len(num_filtered) > 0:
        corr_matrix = df_train[num_filtered].corr()
        fig = plt.figure(figsize=(16, 12))
        mask = np.triu(corr_matrix)
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", 
                   linewidths=0.5, mask=mask, cbar_kws={'label': 'Correlation'})
        plt.title('Correlation Matrix - Numerical Features', fontsize=14, fontweight='bold')
        save_plot(fig, '08_correlation_heatmap', plot_dir)

    # 3.5: K-Means Clustering Analysis
    print("\n[3.5] K-Means Clustering Analysis...")
    cluster_features = [c for c in num_filtered if not c.startswith('Payment_Behaviour_')]
    X_cluster = df_train[cluster_features]

    scaler_cluster = StandardScaler()
    X_scaled = scaler_cluster.fit_transform(X_cluster)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(X_pca, columns=['PC1', 'PC2'], index=df_train.index)
    pca_df['Cluster'] = cluster_labels
    pca_df['Credit_Score'] = df_train['Credit_Score'].values
    pca_df['Credit_Score_Label'] = pca_df['Credit_Score'].map(credit_score_labels)

    fig = plt.figure(figsize=(14, 7))

    plt.subplot(1, 2, 1)
    sns.scatterplot(x='PC1', y='PC2', hue='Cluster', palette='viridis', 
                   data=pca_df, legend='full', alpha=0.6)
    plt.title('K-Means Clusters (PCA)', fontsize=12, fontweight='bold')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')

    plt.subplot(1, 2, 2)
    sns.scatterplot(x='PC1', y='PC2', hue='Credit_Score_Label', palette='viridis',
                   data=pca_df, legend='full', alpha=0.6)
    plt.title('Actual Credit Scores (PCA)', fontsize=12, fontweight='bold')
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')

    save_plot(fig, '09_kmeans_clustering', plot_dir)

    # 3.6: LDA Visualization
    print("\n[3.6] LDA Dimensionality Reduction...")
    X_lda_features = df_train.drop('Credit_Score', axis=1)
    y_lda = df_train['Credit_Score']

    lda = LinearDiscriminantAnalysis(n_components=2)
    X_lda = lda.fit_transform(X_lda_features, y_lda)

    lda_df = pd.DataFrame(X_lda, columns=['LDA1', 'LDA2'], index=df_train.index)
    lda_df['Credit_Score'] = y_lda
    lda_df['Credit_Score_Label'] = lda_df['Credit_Score'].map(credit_score_labels)

    fig = plt.figure(figsize=(10, 7))
    sns.scatterplot(x='LDA1', y='LDA2', hue='Credit_Score_Label', palette='viridis',
                   data=lda_df, legend='full', alpha=0.6)
    plt.title('LDA Components by Credit Score', fontsize=14, fontweight='bold')
    plt.xlabel('LDA Component 1')
    plt.ylabel('LDA Component 2')
    save_plot(fig, '10_lda_visualization', plot_dir)

    # 3.7: ANOVA Test
    print("\n[3.7] ANOVA Test for Outstanding_Debt...")
    group_poor = df_train[df_train['Credit_Score'] == 0]['Outstanding_Debt']
    group_std = df_train[df_train['Credit_Score'] == 1]['Outstanding_Debt']
    group_good = df_train[df_train['Credit_Score'] == 2]['Outstanding_Debt']

    f_stat, p_val = stats.f_oneway(group_poor, group_std, group_good)
    print(f"   F-statistic: {f_stat:.4f}, p-value: {p_val:.4f}")
    if p_val < 0.05:
        print("   ✅ Significant difference detected")

    # 3.8: Chi-Square Test
    print("\n[3.8] Chi-Square Test for Credit_Mix...")
    contingency = pd.crosstab(df_train['Credit_Mix'], df_train['Credit_Score'])
    chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
    print(f"   Chi-Square: {chi2:.4f}, p-value: {p_val:.4f}")
    if p_val < 0.05:
        print("   ✅ Significant association detected")

    print("\n✅ Complete EDA finished! All plots saved.")


# ====================================================================================================
# PHASE 4: FEATURE ENGINEERING AND SCALING
# ====================================================================================================

def phase4_feature_engineering(df_train, df_test):
    """
    Feature engineering + StandardScaler + LDA (matching original).
    """
    print("\n" + "="*80)
    print("PHASE 4: FEATURE ENGINEERING AND SCALING")
    print("="*80)

    print("\n[4.1] Creating engineered features...")
    df_train['Debt_to_Income_Ratio'] = (df_train['Total_EMI_per_month'] * 12) / df_train['Annual_Income']
    df_test['Debt_to_Income_Ratio'] = (df_test['Total_EMI_per_month'] * 12) / df_test['Annual_Income']

    df_train['Disposable_Income'] = (df_train['Monthly_Inhand_Salary'] - 
                                     df_train['Total_EMI_per_month'] - 
                                     df_train['Amount_invested_monthly'])
    df_test['Disposable_Income'] = (df_test['Monthly_Inhand_Salary'] - 
                                    df_test['Total_EMI_per_month'] - 
                                    df_test['Amount_invested_monthly'])

    df_train['Credit_History_Utilization'] = df_train['Num_of_Loan'] / df_train['Total_History_Months']
    df_test['Credit_History_Utilization'] = df_test['Num_of_Loan'] / df_test['Total_History_Months']

    df_train.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_test.replace([np.inf, -np.inf], np.nan, inplace=True)

    print("[4.2] Scaling numerical features...")
    target = df_train['Credit_Score']
    df_train_features = df_train.drop('Credit_Score', axis=1)

    num_cols = df_train_features.select_dtypes(include=['float64', 'int64']).columns.tolist()
    binary_cols = [c for c in num_cols if df_train_features[c].nunique() <= 2 and 
                   df_train_features[c].isin([0, 1]).all()]
    cols_to_scale = [c for c in num_cols if c not in binary_cols]

    scaler = StandardScaler()
    df_train_features[cols_to_scale] = scaler.fit_transform(df_train_features[cols_to_scale])
    df_test[cols_to_scale] = scaler.transform(df_test[cols_to_scale])

    df_train = pd.concat([df_train_features, target], axis=1)

    print(f"Scaled {len(cols_to_scale)} features")
    print("\n✅ Feature engineering complete!")

    return df_train, df_test, scaler


# ====================================================================================================
# PHASE 5: MODEL TRAINING AND EVALUATION
# ====================================================================================================

def phase5_model_training(df_train, df_test, y_test, le, plot_dir='./credit_score_plots'):
    """
    Train Logistic Regression, Random Forest, XGBoost with hyperparameter tuning.
    """
    print("\n" + "="*80)
    print("PHASE 5: MODEL TRAINING AND EVALUATION")
    print("="*80)

    X_train = df_train.drop('Credit_Score', axis=1)
    y_train = df_train['Credit_Score']
    X_test = df_test
    y_test_enc = le.transform(y_test)

    results = {}

    # Logistic Regression
    print("\n[5.1] Logistic Regression...")
    lr = LogisticRegression(solver='liblinear', multi_class='ovr', max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    f1_lr = f1_score(y_test_enc, y_pred_lr, average='macro')
    results['Logistic Regression'] = {'model': lr, 'f1': f1_lr, 'predictions': y_pred_lr}
    print(f"   Macro F1: {f1_lr:.4f}")

    # Random Forest with GridSearch
    print("\n[5.2] Random Forest with Grid Search...")
    param_grid_rf = {'n_estimators': [100, 200], 'max_depth': [10, 20], 'min_samples_split': [2, 5]}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_rf, 
                          scoring='f1_macro', cv=cv, n_jobs=-1, verbose=1)
    grid_rf.fit(X_train, y_train)
    best_rf = grid_rf.best_estimator_
    y_pred_rf = best_rf.predict(X_test)
    f1_rf = f1_score(y_test_enc, y_pred_rf, average='macro')
    results['Random Forest'] = {'model': best_rf, 'f1': f1_rf, 'predictions': y_pred_rf}
    print(f"   Best params: {grid_rf.best_params_}")
    print(f"   Macro F1: {f1_rf:.4f}")

    # XGBoost with GridSearch
    print("\n[5.3] XGBoost with Grid Search...")
    param_grid_xgb = {'n_estimators': [100, 200], 'learning_rate': [0.01, 0.1], 'max_depth': [3, 6]}
    xgb_base = xgb.XGBClassifier(objective='multi:softmax', num_class=3, eval_metric='mlogloss',
                                 use_label_encoder=False, random_state=42)
    grid_xgb = GridSearchCV(xgb_base, param_grid_xgb, scoring='f1_macro', cv=cv, n_jobs=-1, verbose=1)
    grid_xgb.fit(X_train, y_train)
    best_xgb = grid_xgb.best_estimator_
    y_pred_xgb = best_xgb.predict(X_test)
    f1_xgb = f1_score(y_test_enc, y_pred_xgb, average='macro')
    results['XGBoost'] = {'model': best_xgb, 'f1': f1_xgb, 'predictions': y_pred_xgb}
    print(f"   Best params: {grid_xgb.best_params_}")
    print(f"   Macro F1: {f1_xgb:.4f}")

    # Model Comparison
    print("\n" + "="*80)
    print("MODEL COMPARISON")
    print("="*80)
    for name, res in results.items():
        print(f"{name:20s}: F1 = {res['f1']:.4f}")

    best_name = max(results, key=lambda x: results[x]['f1'])
    best_model = results[best_name]['model']
    print(f"\n🏆 BEST MODEL: {best_name} (F1 = {results[best_name]['f1']:.4f})")

    # Detailed Report
    print("\n" + "="*80)
    print(f"DETAILED REPORT: {best_name}")
    print("="*80)
    y_pred_best = results[best_name]['predictions']
    print(classification_report(y_test_enc, y_pred_best, target_names=['Poor', 'Standard', 'Good']))

    # Save confusion matrices
    print("\n[5.4] Saving confusion matrices...")
    for model_name, res in results.items():
        cm = confusion_matrix(y_test_enc, res['predictions'])
        fig = plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                   xticklabels=['Poor', 'Standard', 'Good'],
                   yticklabels=['Poor', 'Standard', 'Good'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        filename = f'cm_{model_name.replace(" ", "_").lower()}'
        save_plot(fig, filename, plot_dir)

    # Save feature importance
    print("\n[5.5] Saving feature importance...")
    for model_name in ['Random Forest', 'XGBoost']:
        if model_name in results:
            model = results[model_name]['model']
            if hasattr(model, 'feature_importances_'):
                imp = model.feature_importances_
                indices = np.argsort(imp)[-15:]
                fig = plt.figure(figsize=(10, 8))
                plt.barh(range(len(indices)), imp[indices], color='steelblue')
                plt.yticks(range(len(indices)), [X_train.columns[i] for i in indices])
                plt.xlabel('Feature Importance')
                plt.title(f'Top 15 Features - {model_name}', fontsize=14, fontweight='bold')
                filename = f'fi_{model_name.replace(" ", "_").lower()}'
                save_plot(fig, filename, plot_dir)

    print("\n✅ Model training complete!")
    return results, best_model


# ====================================================================================================
# MAIN EXECUTION
# ====================================================================================================

def main(file_path=None, environment='auto', output_path=None, plot_dir='./credit_score_plots'):
    """
    Execute complete 5-phase pipeline with all original analyses.
    """
    print("\n" + "🚀 "*40)
    print("COMPLETE CREDIT SCORE CLASSIFICATION PIPELINE")
    print("🚀 "*40)

    plot_dir = setup_plot_directory(plot_dir)

    # Phase 1
    df_train, df_test, actual = phase1_load_and_split(file_path, environment)

    # Phase 2
    df_train, df_test, le = phase2_preprocess_data(df_train, df_test)

    # Phase 3 - COMPLETE EDA
    phase3_complete_eda(df_train, plot_dir)

    # Phase 4
    df_train, df_test, scaler = phase4_feature_engineering(df_train, df_test)

    # Phase 5
    results, best_model = phase5_model_training(df_train, df_test, actual, le, plot_dir)

    # Save predictions
    if output_path:
        predictions = best_model.predict(df_test)
        pred_labels = le.inverse_transform(predictions)
        output_df = df_test.copy()
        output_df['Predicted_Credit_Score'] = pred_labels
        output_df.to_csv(output_path, index=False)
        print(f"\n💾 Predictions saved: {output_path}")

    print("\n" + "="*80)
    print(f"📊 ALL PLOTS SAVED TO: {os.path.abspath(plot_dir)}")
    print("="*80)

    plot_files = [f for f in os.listdir(plot_dir) if f.endswith('.jpg')]
    print("\n📋 Generated Plots:")
    for i, f in enumerate(sorted(plot_files), 1):
        print(f"   {i:2d}. {f}")

    print("\n" + "✅ "*40)
    print("COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    print("✅ "*40)

    return results, best_model, le, scaler


# ====================================================================================================
# ENTRY POINT
# ====================================================================================================

if __name__ == "__main__":
    # Run complete pipeline
    results, model, le, scaler = main('dataset.csv')

    # Save model artifacts
    import joblib
    joblib.dump(model, 'best_credit_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
    print("\n💾 Model artifacts saved!")
