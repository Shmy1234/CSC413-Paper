import torch
import torch.nn as nn

class Joint(nn.Module):
    def __init__(self, inputSize=3, hiddenSize=32):
        nn.Module.__init__(self)
        self.lstm = nn.LSTM(inputSize, hiddenSize, batch_first=True)
        self.clsHead = nn.Linear(hiddenSize, 1)
        self.regHead = nn.Linear(hiddenSize, 1)

    def forward(self, x, lens):
        hidden, _ = self.lstm(x)
        rows = torch.arange(len(x), device=x.device)
        last = hidden[rows, lens.to(x.device) - 1]
        return self.clsHead(last), self.regHead(last)

def pred(model, data, batchSize=64):
    device = next(model.parameters()).device
    clsOut = []
    regOut = []
    model.eval()

    with torch.no_grad():
        for i in range(0, len(data["X"]), batchSize):
            x = data["X"][i:i + batchSize].to(device)
            lens = data["lengths"][i:i + batchSize].to(device)
            logits, values = model(x, lens)
            clsOut.append(logits.cpu())
            regOut.append(values.cpu())

    return torch.cat(clsOut), torch.cat(regOut)


def fit(model, trainData, valData, clsScore, epochs=20, batchSize=64, lr=0.001,
        saveName="joint", regScore=None, norm=None, clsWeight=1, regWeight=1,
        weightDecay=0):
    n = len(trainData["X"])
    device = next(model.parameters()).device
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weightDecay)
    clsLoss = nn.BCEWithLogitsLoss()
    regLoss = nn.MSELoss()
    hist = {"train": [], "val": [], "ap": []}
    bestAp = -float("inf")
    bestMae = float("inf")
    if regScore is not None:
        hist["mae"] = []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n)
        trainSum = 0

        for i in range(0, n, batchSize):
            ids = order[i:i + batchSize]
            x = trainData["X"][ids].to(device)
            lens = trainData["lengths"][ids].to(device)
            labels = trainData["y_cls"][ids].to(device)
            target = trainData["y_reg"][ids].to(device)

            opt.zero_grad()
            logits, values = model(x, lens)
            loss = clsWeight * clsLoss(logits, labels) + regWeight * regLoss(values, target)
            loss.backward()
            opt.step()

            trainSum += loss.item() * len(ids)

        logits, values = pred(model, valData, batchSize)
        labels = valData["y_cls"].detach().cpu()
        target = valData["y_reg"].detach().cpu()

        valLoss = (clsWeight * clsLoss(logits, labels) + regWeight * regLoss(values, target)).item()
        ap = clsScore(torch.sigmoid(logits), labels)["ap"]

        hist["train"].append(trainSum / n)
        hist["val"].append(valLoss)
        hist["ap"].append(ap)

        if ap > bestAp:
            bestAp = ap
            torch.save(model.state_dict(), f"{saveName}_ap.pt")

        if regScore is not None:
            mae = regScore(values, valData["actual_activity"], norm["mean"], norm["std"])["mae"]
            hist["mae"].append(mae)
            if mae < bestMae:
                bestMae = mae
                torch.save(model.state_dict(), f"{saveName}_mae.pt")

        print(epoch + 1, trainSum / n, valLoss, ap)

    model.load_state_dict(torch.load(f"{saveName}_ap.pt", map_location=device, weights_only=True))

    return hist
