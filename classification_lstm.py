import torch
import torch.nn as nn

class ClassLstm(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.lstm = nn.LSTM(3, 32, batch_first=True)
        self.clsHead = nn.Linear(32, 1)

    def forward(self, x, lens):
        hidden, _ = self.lstm(x)
        rows = torch.arange(len(x), device=x.device)
        last = hidden[rows, lens.to(x.device) - 1]
        return self.clsHead(last)