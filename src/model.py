import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, confusion_matrix, recall_score

def train(random_state: int = 42) -> Pipeline:
    """
    Trains a Random Forest baseline classifier on the training split.
    """
    # Load data
    features_df = pd.read_parquet('data/features/all_beats.parquet')
    splits_df = pd.read_csv('data/splits/splits.csv')
    
    # Ensure record_id and patient_id types match for join
    features_df['record_id'] = features_df['record_id'].astype(str)
    features_df['patient_id'] = features_df['patient_id'].astype(str)
    splits_df['record_id'] = splits_df['record_id'].astype(str)
    splits_df['patient_id'] = splits_df['patient_id'].astype(str)
    
    # Join and filter for train split
    df = features_df.merge(splits_df, on=['record_id', 'patient_id'])
    train_df = df[df['split'] == 'train'].copy()
    
    # Target: binary label — 'normal' if beat_label == 'N', else 'abnormal'
    # The column name in parquet was 'label' based on research
    y_train = (train_df['label'] != 'N').astype(int) 
    
    # Features: all numeric columns except record_id, patient_id, beat_idx, label, split
    drop_cols = ['record_id', 'patient_id', 'beat_idx', 'label', 'split']
    X_train = train_df.drop(columns=drop_cols)
    
    # Fit Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=random_state))
    ])
    pipeline.fit(X_train, y_train)
    
    # Save model
    os.makedirs('data/models', exist_ok=True)
    joblib.dump(pipeline, 'data/models/baseline.pkl')
    
    return pipeline

def evaluate(model: Pipeline) -> dict:
    """
    Evaluates the model on val and test splits at the patient level.
    """
    ABNORMAL_THRESHOLD = 0.10
    features_df = pd.read_parquet('data/features/all_beats.parquet')
    splits_df = pd.read_csv('data/splits/splits.csv')
    
    features_df['record_id'] = features_df['record_id'].astype(str)
    features_df['patient_id'] = features_df['patient_id'].astype(str)
    splits_df['record_id'] = splits_df['record_id'].astype(str)
    splits_df['patient_id'] = splits_df['patient_id'].astype(str)
    
    df = features_df.merge(splits_df, on=['record_id', 'patient_id'])
    
    results = {}
    summary_data = []
    
    drop_cols = ['record_id', 'patient_id', 'beat_idx', 'label', 'split']
    
    for split_name in ['val', 'test']:
        split_df = df[df['split'] == split_name].copy()
        
        # Beat-level targets and predictions
        y_true_beats = (split_df['label'] != 'N').astype(int)
        X_split = split_df.drop(columns=drop_cols)
        y_pred_beats = model.predict(X_split)
        
        # Patient-level aggregation
        # A patient is 'abnormal' (1) if >10% of their beats are predicted abnormal
        patient_results = split_df[['patient_id']].copy()
        patient_results['y_true_beat'] = y_true_beats
        patient_results['y_pred_beat'] = y_pred_beats
        
        patient_summary = patient_results.groupby('patient_id').agg({
            'y_true_beat': 'mean',
            'y_pred_beat': 'mean'
        })
        
        y_true_patient = (patient_summary['y_true_beat'] > ABNORMAL_THRESHOLD).astype(int)
        y_pred_patient = (patient_summary['y_pred_beat'] > ABNORMAL_THRESHOLD).astype(int)
        
        # Compute metrics
        f1 = f1_score(y_true_patient, y_pred_patient)
        cm = confusion_matrix(y_true_patient, y_pred_patient, labels=[0, 1])
        recall_n = recall_score(y_true_patient, y_pred_patient, pos_label=0)
        recall_a = recall_score(y_true_patient, y_pred_patient, pos_label=1)
        
        # Dummy Baseline
        # Re-load train data for dummy fit
        train_df = df[df['split'] == 'train'].copy()
        
        # Aggregating train to patient level for Dummy fit
        train_patient_summary = train_df[['patient_id', 'label']].copy()
        train_patient_summary['y_true_beat'] = (train_patient_summary['label'] != 'N').astype(int)
        y_train_patient = (train_patient_summary.groupby('patient_id')['y_true_beat'].mean() > ABNORMAL_THRESHOLD).astype(int)
        
        dummy = DummyClassifier(strategy='most_frequent')
        dummy.fit(np.zeros((len(y_train_patient), 1)), y_train_patient)
        y_pred_dummy = dummy.predict(np.zeros((len(y_true_patient), 1)))
        
        dummy_f1 = f1_score(y_true_patient, y_pred_dummy)
        dummy_recall_n = recall_score(y_true_patient, y_pred_dummy, pos_label=0, zero_division=0)
        dummy_recall_a = recall_score(y_true_patient, y_pred_dummy, pos_label=1, zero_division=0)
        
        results[split_name] = {
            'f1': f1,
            'confusion_matrix': cm,
            'recall_normal': recall_n,
            'recall_abnormal': recall_a
        }
        
        summary_data.append({
            'split': split_name,
            'f1': f1,
            'recall_normal': recall_n,
            'recall_abnormal': recall_a,
            'baseline_f1': dummy_f1,
            'baseline_recall_normal': dummy_recall_n,
            'baseline_recall_abnormal': dummy_recall_a
        })
        
        # Save confusion matrix
        np.save(f'data/models/confusion_{split_name}.npy', cm)
        
    # Save summary metrics
    pd.DataFrame(summary_data).to_csv('data/models/patient_metrics.csv', index=False)
    
    return results
