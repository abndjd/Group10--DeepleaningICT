import torch
import torch.nn as nn

class SimpleBiLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_classes=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)
        
    def forward(self, text):
        x = self.embedding(text)
        lstm_out, _ = self.lstm(x)
        sentence_features = torch.mean(lstm_out, dim=1)
        # Dòng return đã được đưa về đúng vị trí trong hàm forward
        return self.fc(sentence_features)

# Khối test nằm dưới cùng và sát lề trái
if __name__ == "__main__":
    model = SimpleBiLSTM(vocab_size=1000)
    dummy_input = torch.randint(low=0, high=1000, size=(4, 10))
    output = model(dummy_input)
    
    print("Đầu vào (Batch, Seq_len):", dummy_input.shape)
    print("Đầu ra (Batch, Num_classes):", output.shape)