"""
visualize_sampled_data_q_model.py
---------------------------------
CLI tool to visualize sampled Q-model data from a pickle file.
Uses `src.q_model_utils.visualize_all_sampled_sessions` to generate plots.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import argparse
from src.q_model_utils import visualize_all_sampled_sessions

def main():
    parser = argparse.ArgumentParser(description='Visualize Q-Model Data from Pickle (Concatenated)')
    parser.add_argument('file_path', type=str, help='Path to the .pkl file')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.file_path):
        print(f"Error: File not found: {args.file_path}")
        return
        
    print(f"Loading {args.file_path}...")
    with open(args.file_path, 'rb') as f:
        loaded_data = pickle.load(f)
    
    # Unified data structure
    sessions_data = loaded_data['sessions']
        
    print(f"Loaded {len(sessions_data)} sessions.")
    
    # --- Detrending Logic ---
    weights = []
    indices = []
    for i, s in enumerate(sessions_data):
        w = s.get('initial_weight')
        if w is not None and not np.isnan(w):
            weights.append(w)
            indices.append(i)
            
    detrended_weights_list = [np.nan] * len(sessions_data)
    p = None
    
    if len(weights) > 3:
        # Fit polynomial (Degree 3 to capture the hump)
        z = np.polyfit(indices, weights, 3)
        p = np.poly1d(z)
        
        trend = p(indices)
        mean_weight = np.mean(weights)
        
        detrended_values = mean_weight + (weights - trend)
        
        for idx, val in zip(indices, detrended_values):
            detrended_weights_list[idx] = val
            
    mouse_name = os.path.basename(args.file_path).split('_')[0]
    save_path = os.path.splitext(args.file_path)[0] + '_visualization.png'
    
    visualize_all_sampled_sessions(sessions_data, mouse_name, save_path, detrended_weights=detrended_weights_list, polynomial_trend=p)

if __name__ == "__main__":
    main()
