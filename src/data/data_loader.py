import pandas as pd
from torch.utils.data import Dataset, DataLoader

class SpamReviewDataset(Dataset):
    def __init__(self, df, split_name='train'):
        data = df[df['type'] == split_name]
        self.texts = data['Comment'].astype(str).tolist()
        self.labels = data['Label'].astype(int).tolist()
        self.spam_labels = data['SpamLabel'].astype(int).tolist()
        self.split = split_name
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        return {
            'text': self.texts[idx],
            'Label': self.labels[idx],
            'SpamLabel': self.spam_labels[idx],
            'split': self.split
        }

def get_all_dataloaders(csv_file, batch_size=32):
    df = pd.read_csv(csv_file)
    loaders = {}
    for split in ['train', 'dev', 'test']:
        ds = SpamReviewDataset(df, split)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == 'train'))
    return loaders