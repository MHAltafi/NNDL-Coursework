import torch


def r2score(y_true, y_pred):
    numerator = torch.sum((y_pred - y_true) ** 2)
    denominator = torch.sum((y_true - y_true.mean()) ** 2)
    return 1 - numerator / denominator


def mae(y_true, y_pred):
    return torch.mean(torch.abs(y_true - y_pred))


def mse(y_true, y_pred):
    return torch.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    return torch.sqrt(mse(y_true, y_pred))


def regression_metrics(y_true, y_pred):
    return {
        "r2": r2score(y_true, y_pred).item(),
        "mae": mae(y_true, y_pred).item(),
        "mse": mse(y_true, y_pred).item(),
        "rmse": rmse(y_true, y_pred).item(),
    }

