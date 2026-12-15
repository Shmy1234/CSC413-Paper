import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


class ClassLstm(nn.Module):
    def __init__(self, inputSize=3, hiddenSize=32):
        super().__init__()
        self.lstm = nn.LSTM(inputSize, hiddenSize, batch_first=True)
        self.clsHead = nn.Linear(hiddenSize, 1)

    def forward(self, x, lens):
        hidden, _ = self.lstm(x)
        rows = torch.arange(len(x), device=x.device)
        last = hidden[rows, lens.to(x.device) - 1]
        return self.clsHead(last)


def pred(model, data, batchSize=64):
    device = next(model.parameters()).device
    outputs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(data['X']), batchSize):
            x = data['X'][i:i + batchSize].to(device)
            lens = data['lengths'][i:i + batchSize].to(device)
            outputs.append(model(x, lens).cpu())

    return torch.cat(outputs)


def fit(model, trainData, valData, epochs=40, batchSize=64, lr=0.001,
        weightDecay=0, saveName='classification'):
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weightDecay)
    lossFn = nn.BCEWithLogitsLoss()
    hist = {'train': [], 'val': [], 'ap': [], 'bestEpoch': 0}
    bestAp = -float('inf')

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(trainData['X']))
        trainSum = 0.0

        for i in range(0, len(trainData['X']), batchSize):
            ids = order[i:i + batchSize]
            x = trainData['X'][ids].to(device)
            lens = trainData['lengths'][ids].to(device)
            labels = trainData['y_cls'][ids].to(device)
            opt.zero_grad()
            logits = model(x, lens)
            loss = lossFn(logits, labels)
            loss.backward()
            opt.step()
            trainSum += loss.item() * len(ids)

        logits = pred(model, valData, batchSize)
        valLoss = lossFn(logits, valData['y_cls'].cpu()).item()
        scores = torch.sigmoid(logits).numpy().reshape(-1)
        labels = valData['y_cls'].detach().cpu().numpy().reshape(-1)
        ap = float(average_precision_score(labels, scores))
        hist['train'].append(trainSum / len(trainData['X']))
        hist['val'].append(valLoss)
        hist['ap'].append(ap)

        if ap > bestAp:
            bestAp = ap
            hist['bestEpoch'] = epoch + 1
            torch.save(model.state_dict(), f'{saveName}_ap.pt')

        print(epoch + 1, hist['train'][-1], valLoss, ap)

    model.load_state_dict(torch.load(f'{saveName}_ap.pt', map_location=device, weights_only=True))
    return hist