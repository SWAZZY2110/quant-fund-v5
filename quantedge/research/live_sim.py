from core.portfolio.portfolio import Portfolio

def run_portfolio_sim(data_dict, strategies, initial_capital=10_000):

    portfolio = Portfolio(initial_capital)

    # assume all tickers share same timeline
    tickers = list(data_dict.keys())
    df = data_dict[tickers[0]]

    for i in range(len(df)):
        timestamp = df.index[i]

        prices = {}
        for t in tickers:
            prices[t] = data_dict[t]["Close"].iloc[i]

        # update portfolio value
        portfolio.update_equity(timestamp, prices)

    return portfolio
