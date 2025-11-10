# feature_extraction.py
# Comprehensive feature extraction for financial time series analysis
# Includes technical indicators, news sentiment analysis, and data export

import json
import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
from typing import Optional

# Optional sentiment analysis
try:
    from nltk.sentiment import SentimentIntensityAnalyzer
    import nltk
except Exception:
    SentimentIntensityAnalyzer = None
    nltk = None

# Optional RSS parser for news
try:
    import feedparser
except Exception:
    feedparser = None

# Default configuration
DEFAULT_TICKER = "BTC-USD"
DEFAULT_START = "2024-01-01" 
# Always fetch up to today for continuous learning
DEFAULT_END = dt.datetime.now().strftime("%Y-%m-%d")
NEWS_DAYS = 365  # days window for fetching/aggregating news
DATASET_DIR = "dataset"  # directory to save all dataset files

import os
# Ensure dataset directory exists
os.makedirs(DATASET_DIR, exist_ok=True)


def extract_basic_features(ticker: str = DEFAULT_TICKER, 
                          start: str = DEFAULT_START, 
                          end: str = DEFAULT_END,
                          save_files: bool = True) -> pd.DataFrame:
    """Extract basic price and volume data for a given ticker.
    
    Args:
        ticker: Stock/crypto symbol (e.g., 'BTC-USD', 'AAPL')
        start: Start date in YYYY-MM-DD format
        end: End date in YYYY-MM-DD format
        save_files: Whether to save data to CSV and JSON files
        
    Returns:
        DataFrame with Close and Volume columns
    """
    data = yf.download(ticker, start=start, end=end)
    if data.empty:
        raise RuntimeError(f"No data downloaded for {ticker}; check ticker or dates.")
    
    # Extract Close and Volume
    data = data[["Close", "Volume"]]
    print(f"Downloaded {len(data)} records for {ticker}")
    print(data.head())
    
    if save_files:
        # Save as CSV
        csv_filename = os.path.join(DATASET_DIR, f"data_{ticker.replace('-', '_')}.csv")
        data.to_csv(csv_filename)
        print(f"Data saved to {csv_filename}")
        
        # Save as JSON
        json_filename = os.path.join(DATASET_DIR, f"data_{ticker.replace('-', '_')}.json")
        data.to_json(json_filename, orient="records", date_format="iso")
        print(f"Data saved to {json_filename}")
    
    return data


def build_technical_indicators(df_prices: pd.DataFrame) -> pd.DataFrame:
    """Build technical indicators from price data.
    
    Args:
        df_prices: DataFrame with Close and Volume columns
        
    Returns:
        DataFrame with added technical indicators
    """
    # Ensure proper dtypes and handle MultiIndex columns from yfinance
    if isinstance(df_prices.columns, pd.MultiIndex):
        df_prices.columns = [c[0] if isinstance(c, tuple) else c for c in df_prices.columns]
    
    cols = ["Close", "Volume"]
    df_feat = df_prices[cols].astype("float32").copy()
    
    # Add date column from index
    df_feat.index = pd.to_datetime(df_feat.index)
    df_feat["Date"] = df_feat.index.date
    
    # Technical indicators (using past data only to avoid leakage)
    df_feat["ret1"] = np.log(df_feat["Close"] / df_feat["Close"].shift(1))  # 1-day return
    df_feat["vol20"] = df_feat["ret1"].rolling(20, min_periods=20).std()  # 20-day volatility
    df_feat["sma20"] = df_feat["Close"].rolling(20, min_periods=20).mean()  # 20-day SMA
    df_feat["sma50"] = df_feat["Close"].rolling(50, min_periods=50).mean()  # 50-day SMA
    df_feat["ema20"] = df_feat["Close"].ewm(span=20, adjust=False).mean()  # 20-day EMA
    
    # Additional technical indicators
    df_feat["rsi14"] = calculate_rsi(df_feat["Close"], window=14)
    df_feat["bb_upper"], df_feat["bb_lower"] = calculate_bollinger_bands(df_feat["Close"])
    df_feat["macd"], df_feat["macd_signal"] = calculate_macd(df_feat["Close"])
    
    # Drop rows with NaN values (warmup period)
    df_feat = df_feat.dropna().copy()
    df_feat.reset_index(drop=True, inplace=True)
    
    return df_feat


def calculate_rsi(prices: pd.Series, window: int = 14) -> pd.Series:
    """Calculate Relative Strength Index (RSI)."""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_bollinger_bands(prices: pd.Series, window: int = 20, num_std: float = 2) -> tuple[pd.Series, pd.Series]:
    """Calculate Bollinger Bands."""
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper_band = sma + (std * num_std)
    lower_band = sma - (std * num_std)
    return upper_band, lower_band


def calculate_macd(prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[pd.Series, pd.Series]:
    """Calculate MACD (Moving Average Convergence Divergence)."""
    exp1 = prices.ewm(span=fast).mean()
    exp2 = prices.ewm(span=slow).mean()
    macd = exp1 - exp2
    signal_line = macd.ewm(span=signal).mean()
    return macd, signal_line


def fetch_news_yfinance(symbol: str, days: int = NEWS_DAYS) -> pd.DataFrame:
    """Fetch recent news via yfinance API.
    
    Returns DataFrame with columns: datetime, date, title, publisher, link
    """
    try:
        items = yf.Ticker(symbol).news or []
    except Exception:
        items = []

    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days)
    rows = []
    terms = derive_news_search_terms(symbol)
    
    for item in items:
        ts = dt.datetime.utcfromtimestamp(item.get("providerPublishTime", 0))
        if ts >= cutoff:
            title = (item.get("title", "") or "").strip()
            if terms:
                tl = title.lower()
                if not any(term in tl for term in terms):
                    continue
            rows.append({
                "datetime": ts,
                "date": ts.date(),
                "title": title,
                "publisher": item.get("publisher", ""),
                "link": item.get("link", ""),
            })
    return pd.DataFrame(rows)


def fetch_news_rss(symbol: str, days: int = NEWS_DAYS) -> pd.DataFrame:
    """Fetch recent headlines from RSS feeds and filter for the symbol.
    
    Returns columns: datetime (UTC), date, title, publisher, link
    """
    base_feeds = [
        ("Yahoo Finance", "https://finance.yahoo.com/rss/"),
        ("Reuters Business", "https://feeds.reuters.com/reuters/businessNews"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/?outputType=xml"),
    ]
    
    if feedparser is None:
        return pd.DataFrame(columns=["datetime", "date", "title", "publisher", "link"])
    
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days)
    rows = []
    search_terms = derive_news_search_terms(symbol)
    
    # Add Google News query feeds for top terms
    query_feeds = []
    for term in search_terms[:5]:
        q = term.replace(" ", "%20")
        query_feeds.append((
            f"Google News: {term}",
            f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en",
        ))
    
    feeds = base_feeds + query_feeds
    
    for publisher, url in feeds:
        try:
            feed = feedparser.parse(url)
        except Exception:
            continue
            
        for entry in getattr(feed, "entries", []) or []:
            title = (entry.get("title") or "").strip()
            summary = (entry.get("summary") or entry.get("description") or "").strip()
            
            # Filter headlines that match search terms
            if search_terms:
                tl = title.lower()
                sl = summary.lower()
                if not any((term in tl) or (term in sl) for term in search_terms):
                    continue
            
            link = entry.get("link") or ""
            
            # Parse published time
            published = None
            if entry.get("published_parsed") is not None:
                try:
                    published = dt.datetime(*entry.published_parsed[:6])
                except Exception:
                    published = None
            elif entry.get("updated_parsed") is not None:
                try:
                    published = dt.datetime(*entry.updated_parsed[:6])
                except Exception:
                    published = None
            
            if published is None or published < cutoff:
                continue
                
            rows.append({
                "datetime": published,
                "date": published.date(),
                "title": title,
                "publisher": publisher,
                "link": link,
            })
    
    return pd.DataFrame(rows)


def derive_news_search_terms(symbol: str) -> list[str]:
    """Derive search terms for news filtering based on symbol.
    
    Includes symbol, base symbol, company/asset names and tokens.
    """
    terms: set[str] = set()
    sym = (symbol or "").strip()
    if not sym:
        return []
        
    terms.add(sym)
    
    # Base symbol without suffixes like -USD, .NS, etc.
    base = sym.split("-")[0].split(".")[0]
    if base:
        terms.add(base)
    
    # Try yfinance metadata for names
    try:
        tk = yf.Ticker(sym)
        info = {}
        try:
            info = tk.get_info() or {}
        except Exception:
            info = getattr(tk, "info", {}) or {}
            
        name_candidates = [
            info.get("shortName", ""),
            info.get("longName", ""),
            info.get("displayName", ""),
            info.get("fullExchangeName", ""),
        ]
        
        for name in name_candidates:
            if not name:
                continue
            terms.add(name)
            for token in name.replace("Inc.", "").replace(",", " ").split():
                token = token.strip()
                if len(token) >= 3:
                    terms.add(token)
    except Exception:
        pass
    
    # Crypto-specific heuristics
    u = sym.upper()
    if "BTC" in u or "BITCOIN" in terms:
        terms.update(["bitcoin", "btc", "crypto", "cryptocurrency"])
    if "ETH" in u or "ETHEREUM" in terms:
        terms.update(["ethereum", "eth", "crypto", "cryptocurrency"])
    
    # Common heuristic for Tesla-like stocks
    for t in list(terms):
        if "tesla" in t.lower():
            terms.add("Elon")
            break
    
    # Normalize to lowercase unique list
    return [t.lower() for t in terms if t]


def score_news_sentiment(df_news: pd.DataFrame) -> pd.DataFrame:
    """Add sentiment score using VADER compound score over titles."""
    if df_news is None or df_news.empty:
        return df_news.assign(sentiment=[]) if isinstance(df_news, pd.DataFrame) else pd.DataFrame()

    # Ensure VADER is available
    sia = None
    if SentimentIntensityAnalyzer is not None:
        try:
            sia = SentimentIntensityAnalyzer()
        except Exception:
            pass
    
    if sia is None and nltk is not None:
        try:
            nltk.download('vader_lexicon', quiet=True)
            sia = SentimentIntensityAnalyzer()
        except Exception:
            sia = None

    if sia is None:
        # Fall back to zero sentiment if NLTK unavailable
        return df_news.assign(sentiment=0.0)

    df_news = df_news.copy()
    df_news["sentiment"] = df_news["title"].fillna("").apply(
        lambda t: sia.polarity_scores(t)["compound"]
    )
    return df_news


def aggregate_daily_sentiment(df_news: pd.DataFrame) -> pd.DataFrame:
    """Aggregate news sentiment by day."""
    if df_news is None or df_news.empty:
        return pd.DataFrame({
            "date": pd.Series(dtype='object'),
            "sent_mean": pd.Series(dtype='float32'),
            "sent_max": pd.Series(dtype='float32'),
            "headlines": pd.Series(dtype='int32'),
            "titles": pd.Series(dtype='object'),
        })
    
    out = df_news.groupby("date").agg(
        sent_mean=("sentiment", "mean"),
        sent_max=("sentiment", "max"),
        headlines=("title", "count"),
        titles=("title", lambda s: " | ".join([t for t in s.dropna().astype(str).tolist() if t.strip()])),
    ).reset_index()
    
    return out


def align_news_to_trading_days(df_sent_daily: pd.DataFrame, trading_dates: pd.Series) -> pd.DataFrame:
    """Map news dates to the next available trading day if date is not in trading_dates."""
    if df_sent_daily is None or df_sent_daily.empty:
        return df_sent_daily
        
    # Build a sorted unique list of trading dates
    trading_dates = pd.to_datetime(pd.Series(trading_dates)).dt.strftime("%Y-%m-%d")
    trading_set = set(trading_dates.tolist())

    def next_trading_day_str(d: pd.Timestamp) -> str:
        # Move forward up to 7 days to find a trading date
        cur = pd.to_datetime(d)
        for _ in range(7):
            s = cur.strftime("%Y-%m-%d")
            if s in trading_set:
                return s
            cur += pd.Timedelta(days=1)
        return pd.to_datetime(d).strftime("%Y-%m-%d")

    out = df_sent_daily.copy()
    out["DateStr"] = pd.to_datetime(out["date"]).apply(next_trading_day_str)
    
    # Aggregate again if multiple dates map to same trading day
    out = out.groupby("DateStr").agg(
        sent_mean=("sent_mean", "mean"),
        sent_max=("sent_max", "max"),
        headlines=("headlines", "sum"),
        titles=("titles", lambda s: " | ".join([t for t in s.dropna().astype(str).tolist() if t.strip()])),
    ).reset_index()
    
    return out


def build_and_save_features(df_prices: pd.DataFrame, symbol: str, 
                           start: str = DEFAULT_START, end: str = DEFAULT_END) -> pd.DataFrame:
    """Build comprehensive features including technical indicators and news sentiment.
    
    Args:
        df_prices: DataFrame with price data
        symbol: Stock/crypto symbol
        start: Start date for news search
        end: End date for news search
        
    Returns:
        DataFrame with all features including news sentiment
    """
    # Build technical indicators
    df_feat = build_technical_indicators(df_prices)
    
    # Fetch and process news sentiment
    start_date = pd.to_datetime(start).date()
    end_date = pd.to_datetime(end).date()
    days_span = (end_date - start_date).days + 1
    
    print(f"Fetching news for {symbol}...")
    df_news_yf = fetch_news_yfinance(symbol, days=days_span)
    df_news_rss = fetch_news_rss(symbol, days=days_span)
    
    # Combine news sources
    df_news = pd.concat([df_news_yf, df_news_rss], ignore_index=True) if not (df_news_yf is None and df_news_rss is None) else pd.DataFrame()
    
    if not df_news.empty:
        # Remove duplicates
        df_news = df_news.drop_duplicates(subset=["title", "date"], keep="first")
        print(f"Found {len(df_news)} unique news items for {symbol}")
    else:
        print(f"No news found for {symbol} - using zero-filled features")
    
    # Score sentiment and aggregate daily
    df_news_scored = score_news_sentiment(df_news)
    
    # Save raw news data for inspection
    if not df_news_scored.empty:
        news_csv_path = os.path.join(DATASET_DIR, f"news_{symbol.replace('-', '_')}.csv")
        df_news_scored.sort_values("datetime").to_csv(news_csv_path, index=False)
        print(f"News data saved to {news_csv_path}")
    
    df_sent_daily = aggregate_daily_sentiment(df_news_scored)
    df_sent_daily = align_news_to_trading_days(df_sent_daily, df_feat["Date"])
    
    # Merge features with sentiment data
    df_feat = df_feat.copy()
    df_feat["DateStr"] = pd.to_datetime(df_feat["Date"]).dt.strftime("%Y-%m-%d")
    
    if "date" in df_sent_daily.columns:
        df_sent_daily = df_sent_daily.copy()
        df_sent_daily["DateStr"] = pd.to_datetime(df_sent_daily["date"]).dt.strftime("%Y-%m-%d")
    
    merged = pd.merge(df_feat, df_sent_daily, how="left", on="DateStr")
    
    # Clean up columns
    drop_cols = [c for c in ["date", "DateStr"] if c in merged.columns]
    merged.drop(columns=drop_cols, inplace=True)
    
    # Fill missing sentiment values
    merged.fillna({
        "sent_mean": 0.0, 
        "sent_max": 0.0, 
        "headlines": 0, 
        "titles": "No news"
    }, inplace=True)
    
    # Save comprehensive feature set
    csv_path = os.path.join(DATASET_DIR, f"features_{symbol.replace('-', '_')}.csv")
    merged.to_csv(csv_path, index=False)
    print(f"Features saved to {csv_path}")
    
    # Also save as JSON
    json_path = os.path.join(DATASET_DIR, f"features_{symbol.replace('-', '_')}.json")
    merged_for_json = merged.copy()
    if "Date" in merged_for_json.columns:
        merged_for_json["Date"] = merged_for_json["Date"].astype(str)
    
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(merged_for_json.to_dict(orient="records"), f, ensure_ascii=False, default=str)
    print(f"Features saved to {json_path}")
    
    return merged


def main():
    """Main function to extract features for default or specified ticker."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Financial feature extraction")
    parser.add_argument("--symbol", type=str, default=DEFAULT_TICKER, help="Stock/crypto ticker")
    parser.add_argument("--start", type=str, default=DEFAULT_START, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=DEFAULT_END, help="End date (YYYY-MM-DD)")
    parser.add_argument("--basic-only", action="store_true", help="Extract basic features only")
    args = parser.parse_args()
    
    print(f"Extracting features for {args.symbol} from {args.start} to {args.end}")
    
    # Download price data
    df = yf.download(args.symbol, start=args.start, end=args.end, progress=False)
    if df.empty:
        raise RuntimeError(f"No data downloaded for {args.symbol}; check ticker or dates.")
    
    if args.basic_only:
        # Just basic price/volume features
        result = extract_basic_features(args.symbol, args.start, args.end)
        print(f"✅ Basic features extracted for {args.symbol}")
    else:
        # Full feature extraction including news sentiment
        result = build_and_save_features(df, args.symbol, args.start, args.end)
        print(f"✅ Comprehensive features extracted for {args.symbol}")
    
    return result


if __name__ == "__main__":
    main()







