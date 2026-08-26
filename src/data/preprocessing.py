import pandas as pd

def clean_and_split(input_path, output_path):
    df = pd.read_csv(input_path)
    
    df['Comment'] = df['Comment'].astype(str).str.strip().str.lower()
    df = df.dropna(subset=['Comment'])
    
    valid_text = df.groupby('Comment')['SpamLabel'].nunique()
    valid_text = valid_text[valid_text == 1].index
    df = df[df['Comment'].isin(valid_text)]
    
    df['type_rank'] = df['type'].map({'train': 1, 'dev': 2, 'test': 3})
    df = df.sort_values('type_rank').drop_duplicates(subset=['Comment'], keep='first')
    
    df = df.drop(columns=['type_rank', 'dataset', 'index'], errors='ignore')
    
    df.to_csv(output_path, index=False)

if __name__ == '__main__':
    clean_and_split('data/raw/ViSpamReviews.csv', 'data/processed/vispamreviews_clean.csv')