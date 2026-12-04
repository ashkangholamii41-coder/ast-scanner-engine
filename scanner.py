
import pandas as pd
import numpy as np


def calculate_indicators(df):
    df = df.copy()

    # MACD 12, 26, 9
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()
    df["histogram"] = df["macd"] - df["signal"]

    # RSI 14
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, adjust=False
    ).mean()
    avg_loss = loss.ewm(
        alpha=1/14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # EMA 20 and 50
    df["ema20"] = df["close"].ewm(
        span=20, adjust=False
    ).mean()
    df["ema50"] = df["close"].ewm(
        span=50, adjust=False
    ).mean()

    return df


def detect_signal(df):
    if len(df) < 3:
        return "INSUFFICIENT DATA"

    previous = df.iloc[-2]
    current = df.iloc[-1]

    if (
        previous["macd"] <= previous["signal"]
        and current["macd"] > current["signal"]
    ):
        return "BULLISH CROSS"

    if (
        current["macd"] < current["signal"]
        and current["histogram"] > previous["histogram"]
    ):
        return "NEAR BULLISH CROSS"

    return "NO SIGNAL"


if __name__ == "__main__":
    prices = [
        100, 98, 97, 96, 95, 96, 94, 93, 92, 94,
        95, 96, 94, 93, 95, 97, 98, 100, 102, 101,
        103, 105, 107, 106, 108, 110, 112, 115,
        117, 120, 122, 125, 128, 130, 133, 136
    ]

    data = pd.DataFrame({"close": prices})
    result = calculate_indicators(data)

    print("AST SCANNER ENGINE")
    print("------------------")
    print("MACD:", round(result.iloc[-1]["macd"], 4))
    print("SIGNAL:", round(result.iloc[-1]["signal"], 4))
    print("HISTOGRAM:", round(result.iloc[-1]["histogram"], 4))
    print("RSI:", round(result.iloc[-1]["rsi"], 2))
    print("STATUS:", detect_signal(result))
