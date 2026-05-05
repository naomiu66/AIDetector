import torch
import torch.nn as nn

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, n_hidden, num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.i_h = nn.Embedding(vocab_size, n_hidden)
        self.rnn = nn.LSTM(n_hidden, n_hidden, num_layers, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.h_o = nn.Linear(2 * n_hidden, num_classes)
    
    def forward(self, x):
        _, (h_n, _) = self.rnn(self.i_h(x))
        
        forward = h_n[-2]
        backward = h_n[-1]
        
        last = torch.cat((forward, backward), dim=1)
        out = self.dropout(last)
        
        return self.h_o(out)