import yfinance as yf
import pandas as pd
import numpy as np
import pandas_ta as ta
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

def create_stock(ticker, period):
    """ 
        Args: 
            ticker (str): Ticker stock (e.g. BBCA.JK)
            period (str): Data timeline (e.g. "5y")

        Returns: 
            Dataframe that already been processed and prepared for modelling
    """

    df = yf.download(ticker, period=period, progress=False)
    df['SMA_20'] = df['Close'].rolling(window=20).mean()
    df['SMA_100'] = df['Close'].rolling(window=100).mean()

    df.ta.rsi(append=True, length=14)

    df['Log_Returns'] = np.log(df['Close'] / df['Close']/shift(1))
    df['Target_Returns'] = df['Log_Returns'].shift(-1)
    df=df.dropna()
    return df

def create_3d_data_lstm(df_processed, time_step, train_test_split_ratio):
    feature_list = ['Open', 'High', 'Low', 'Close', 'Volume', 'SMA_20', 'SMA_100', 'RSI_14', 'Log_Returns']
    X = df_processed[feature_list].values
    Y = df_processed['Target_Returns'].values
    scaler = MinMaxScaler(feature_range=(0,1))
    X_scaled = scaler.fit_transform(X)

    dataX, dataY= [], []
    for i in range (len(X_scaled) = time_step):
        a = X_scaled[i:(i+ time_step), :]
        dataX.append(a)
        dataY.append(Y[i + time_step])\

    X_3d = np.array(dataX)
    Y_final = np.array(dataY)

    train_size = int(len(X_3d) * train_test_split_ratio)

    X_train = X_3d[:train_size]
    X_test = X_3d[train_size:]
    Y_train = Y_final[:train_size]
    Y_test = Y_final[train_size:]

    return X_train, Y_train, X_test, Y_test, scaler