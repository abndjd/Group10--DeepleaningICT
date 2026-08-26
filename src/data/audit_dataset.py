import pandas as pd

def audit_data(filepath):
    df = pd.read_csv(filepath)
    print("--- AUDIT REPORT ---")
    
    print(f"Total rows: {len(df)}")
    print(f"Null/empty comments: {df['Comment'].isnull().sum()}")
    print(f"Valid types: {df['type'].unique()}")
    print(f"Valid Labels: {df['Label'].unique()}")
    print(f"Valid SpamLabels: {df['SpamLabel'].unique()}")
    
    print("\n--- Distribution by split and class ---")
    dist = df.groupby(['type', 'SpamLabel']).size().unstack(fill_value=0)
    print(dist)
    
    inconsistent = df[
        ((df['Label'] == 0) & (df['SpamLabel'] != 0)) |
        ((df['Label'] == 1) & (~df['SpamLabel'].isin([1, 2, 3])))
    ]
    print(f"\nInconsistent labels: {len(inconsistent)}")
    if len(inconsistent) > 0:
        inconsistent.to_csv('inconsistent_labels.csv', index=False)
        print("Saved errors to inconsistent_labels.csv")

    df['text_norm'] = df['Comment'].astype(str).str.strip().str.lower()
    
    exact_dups = df.duplicated(subset=['Comment']).sum()
    norm_dups = df.duplicated(subset=['text_norm']).sum()
    print(f"\nExact duplicates: {exact_dups}")
    print(f"Normalized duplicates: {norm_dups}")
    
    grouped = df.groupby('text_norm')['SpamLabel'].nunique()
    conflicting = grouped[grouped > 1].count()
    print(f"Conflicting label duplicates: {conflicting}")
    
    split_counts = df.groupby('text_norm')['type'].nunique()
    cross_split = split_counts[split_counts > 1].count()
    print(f"Cross-split duplicates (Leakage): {cross_split}")

if __name__ == '__main__':
    audit_data('data/raw/ViSpamReviews.csv')