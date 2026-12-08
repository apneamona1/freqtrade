import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class FeatureEngine:
    @staticmethod
    def calculate_spread(bid_price, ask_price):
        if pd.isna(bid_price) or pd.isna(ask_price):
            return np.nan
        return ask_price - bid_price
    
    @staticmethod
    def calculate_mid_price(bid_price, ask_price):
        if pd.isna(bid_price) or pd.isna(ask_price):
            return np.nan
        return (bid_price + ask_price) / 2
    
    @staticmethod
    def calculate_volume_imbalance(bid_volume, ask_volume):
        total_volume = bid_volume + ask_volume
        if total_volume == 0 or pd.isna(total_volume):
            return 0
        return (bid_volume - ask_volume) / total_volume
    
    @staticmethod
    def calculate_depth_imbalance(df, levels=5):
        bid_depth = sum([df.get(f'bid_volume_{i}', 0) for i in range(levels)])
        ask_depth = sum([df.get(f'ask_volume_{i}', 0) for i in range(levels)])
        
        total_depth = bid_depth + ask_depth
        if total_depth == 0:
            return 0
        return (bid_depth - ask_depth) / total_depth
    
    @staticmethod
    def create_features(df, window_size=10):
        if df.empty:
            return df
        
        df = df.copy()
        
        df['best_bid'] = df['bid_price_0']
        df['best_ask'] = df['ask_price_0']
        df['spread'] = FeatureEngine.calculate_spread(df['best_bid'], df['best_ask'])
        df['mid_price'] = FeatureEngine.calculate_mid_price(df['best_bid'], df['best_ask'])
        df['spread_pct'] = (df['spread'] / df['mid_price']) * 100
        
        df['bid_volume_0'] = df['bid_volume_0'].fillna(0)
        df['ask_volume_0'] = df['ask_volume_0'].fillna(0)
        df['volume_imbalance'] = FeatureEngine.calculate_volume_imbalance(
            df['bid_volume_0'], df['ask_volume_0']
        )
        
        depth_imbalances = []
        for idx, row in df.iterrows():
            imbalance = FeatureEngine.calculate_depth_imbalance(row, levels=5)
            depth_imbalances.append(imbalance)
        df['depth_imbalance'] = depth_imbalances
        
        if len(df) > window_size:
            df['mid_price_sma'] = df['mid_price'].rolling(window=window_size, min_periods=1).mean()
            df['mid_price_std'] = df['mid_price'].rolling(window=window_size, min_periods=1).std()
            df['spread_sma'] = df['spread'].rolling(window=window_size, min_periods=1).mean()
            df['volume_imbalance_sma'] = df['volume_imbalance'].rolling(window=window_size, min_periods=1).mean()
        else:
            df['mid_price_sma'] = df['mid_price']
            df['mid_price_std'] = 0
            df['spread_sma'] = df['spread']
            df['volume_imbalance_sma'] = df['volume_imbalance']
        
        if len(df) > 1:
            df['price_change'] = df['mid_price'].diff()
            df['price_change_pct'] = df['mid_price'].pct_change() * 100
        else:
            df['price_change'] = 0
            df['price_change_pct'] = 0
        
        df['total_bid_volume'] = sum([df.get(f'bid_volume_{i}', 0) for i in range(5)])
        df['total_ask_volume'] = sum([df.get(f'ask_volume_{i}', 0) for i in range(5)])
        
        logger.debug(f"Created features for {len(df)} rows with window size {window_size}")
        return df
    
    @staticmethod
    def create_target(df, target_type='direction', forward_periods=1):
        if df.empty or len(df) <= forward_periods:
            return df
        
        df = df.copy()
        
        if target_type == 'direction':
            future_price = df['mid_price'].shift(-forward_periods)
            df['target'] = (future_price > df['mid_price']).astype(int)
        
        elif target_type == 'price':
            df['target'] = df['mid_price'].shift(-forward_periods)
        
        elif target_type == 'volatility':
            df['target'] = df['mid_price'].rolling(window=forward_periods).std().shift(-forward_periods)
        
        else:
            raise ValueError(f"Unknown target type: {target_type}")
        
        df = df[:-forward_periods]
        
        logger.debug(f"Created {target_type} target with forward periods: {forward_periods}")
        return df
    
    @staticmethod
    def get_feature_columns():
        return [
            'spread', 'spread_pct', 'volume_imbalance', 'depth_imbalance',
            'mid_price_sma', 'mid_price_std', 'spread_sma', 'volume_imbalance_sma',
            'price_change', 'price_change_pct', 'total_bid_volume', 'total_ask_volume'
        ]
