import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

def make_splits(random_state: int = 42) -> pd.DataFrame:
    """
    Partitions patients into train, validation, and test splits (70/15/15).
    Stratifies on the presence of rare classes (any label not 'N' or 'V').
    
    Args:
        random_state: Seed for reproducibility.
        
    Returns:
        pd.DataFrame: Columns [record_id, patient_id, split]
    """
    # 1. Read record ids
    records_path = "physionet.org/files/mitdb/1.0.0/RECORDS"
    if not os.path.exists(records_path):
        raise FileNotFoundError(f"Records file not found: {records_path}")
        
    with open(records_path, 'r') as f:
        record_ids = [line.strip() for line in f if line.strip()]

    # 2. Aggregate patient data
    patient_records = []
    for rid in record_ids:
        feature_path = f"data/features/{rid}_beats.parquet"
        if not os.path.exists(feature_path):
            continue
            
        df = pd.read_parquet(feature_path)
        if df.empty:
            continue
            
        # patient_id = first 3 chars of record_id
        pid = rid[:3]
        
        # Rare class indicator: any label NOT 'N' or 'V'
        is_rare = not df['label'].isin(['N', 'V']).all()
        
        patient_records.append({
            'record_id': rid,
            'patient_id': pid,
            'is_rare': is_rare
        })
        
    if not patient_records:
        return pd.DataFrame(columns=['record_id', 'patient_id', 'split'])
        
    df_records = pd.DataFrame(patient_records)
    
    # Group to unique patients for splitting
    unique_patients = df_records.groupby('patient_id').agg({
        'is_rare': 'any'
    }).reset_index()
    
    # 3. Perform Stratified Split (70/15/15)
    try:
        # Split into Train (70%) and Temp (30%)
        train_pids, temp_pids = train_test_split(
            unique_patients['patient_id'],
            test_size=0.30,
            random_state=random_state,
            stratify=unique_patients['is_rare']
        )
        
        # Get labels for temp set to stratify again
        temp_labels = unique_patients[unique_patients['patient_id'].isin(temp_pids)]['is_rare']
        
        # Split Temp into Val (15%) and Test (15%)
        val_pids, test_pids = train_test_split(
            temp_pids,
            test_size=0.50,
            random_state=random_state,
            stratify=temp_labels
        )
    except ValueError as e:
        print(f"Warning: Stratification failed, falling back to random split. Error: {e}")
        train_pids, temp_pids = train_test_split(
            unique_patients['patient_id'],
            test_size=0.30,
            random_state=random_state
        )
        val_pids, test_pids = train_test_split(
            temp_pids,
            test_size=0.50,
            random_state=random_state
        )

    # 4. Map back to records
    df_records['split'] = 'train'
    df_records.loc[df_records['patient_id'].isin(val_pids), 'split'] = 'val'
    df_records.loc[df_records['patient_id'].isin(test_pids), 'split'] = 'test'
    
    result = df_records[['record_id', 'patient_id', 'split']]
    
    # 5. Save the result
    output_dir = "data/splits"
    os.makedirs(output_dir, exist_ok=True)
    result.to_csv(os.path.join(output_dir, "splits.csv"), index=False)
    
    return result

if __name__ == "__main__":
    splits = make_splits()
    print("Splits created successfully.")
    print(splits['split'].value_counts())
