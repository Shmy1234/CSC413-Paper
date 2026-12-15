import torch
import torch.nn as nn
from eval import reg


class RegLstm(nn.Module):
    def __init__(self, inputSize=3, hiddenSize=32):
        nn.Module.__init__(self)
        self.lstm = nn.LSTM(inputSize, hiddenSize, batch_first=True)
        self.regHead = nn.Linear(hiddenSize, 1)

    def forward(self, x, lens):
        hidden, _ = self.lstm(x)
        rows = torch.arange(len(x), device=x.device)
        last = hidden[rows, lens.to(x.device) - 1]
        return self.regHead(last)


def pred(model, data, batchSize=1024):
    regOut = []
    model.eval()

    with torch.no_grad():
        for i in range(0, len(data["X"]), batchSize):
            out = model(data["X"][i:i + batchSize], data["lengths"][i:i + batchSize])
            if isinstance(out, tuple):
                out = out[1]
            regOut.append(out)

    return torch.cat(regOut)


def fit(model, trainData, valData, norm, epochs=40, batchSize=64, lr=0.001, clsWeight=0):
    n = len(trainData["X"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    clsLoss = nn.BCEWithLogitsLoss()
    regLoss = nn.MSELoss()
    hist = {"train": [], "val": [], "mae": []}
    bestMae = float("inf")
    bestState = None

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n)
        trainSum = 0
        for i in range(0, n, batchSize):
            ids = order[i:i + batchSize]
            opt.zero_grad()
            out = model(trainData["X"][ids], trainData["lengths"][ids])
            if isinstance(out, tuple):
                logits, values = out
            else:
                logits, values = None, out
            loss = regLoss(values, trainData["y_reg"][ids])
            if logits is not None and clsWeight > 0:
                loss = loss + clsWeight * clsLoss(logits, trainData["y_cls"][ids])
            loss.backward()
            opt.step()
            trainSum += loss.item() * len(ids)
        values = pred(model, valData)
        mae = reg(values, valData["actual_activity"], norm["mean"], norm["std"])["mae"]
        hist["train"].append(trainSum / n)
        hist["val"].append(regLoss(values, valData["y_reg"]).item())
        hist["mae"].append(mae)
        if mae < bestMae:
            bestMae = mae
            hist["bestEpoch"] = epoch + 1
            bestState = {key: value.clone() for key, value in model.state_dict().items()}

    model.load_state_dict(bestState)
    return hist
