# Aziz Toprak Yılmaz 2300007113 Elif Naz Akdora 2300003761
import os
import pandas as pd
import matplotlib.pyplot as plt

def find_first_file(root_folder):
    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if not file.startswith('.'):
                return os.path.join(root, file)
    return None

def plot_multimodal_signals(eeg_dir, watch_dir):
    eeg_path = find_first_file(eeg_dir)
    watch_path = find_first_file(watch_dir)
    
    print(f"EEG File Path: {eeg_path}")
    print(f"Watch File Path: {watch_path}")
    
    try:
        eeg_df = pd.read_csv(eeg_path)
        watch_df = pd.read_csv(watch_path)
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # EEG Signal
        eeg_channel = eeg_df.columns[1] if len(eeg_df.columns) > 1 else eeg_df.columns[0]
        axes[0].plot(eeg_df[eeg_channel][:500], color='royalblue')
        axes[0].set_title(f'Sample EEG Signal - Channel: {eeg_channel}')
        axes[0].set_ylabel('Amplitude (µV)')
        axes[0].grid(True, alpha=0.3)
        
        # Watch Signal
        watch_channel = watch_df.columns[1] if len(watch_df.columns) > 1 else watch_df.columns[0]
        axes[1].plot(watch_df[watch_channel][:500], color='crimson')
        axes[1].set_title(f'Sample Watch Signal - Channel: {watch_channel}')
        axes[1].set_ylabel('Amplitude')
        axes[1].set_xlabel('Time (Samples)')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('sample_signals.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        print(f"Error loading or plotting data: {e}")

if __name__ == "__main__":
    plot_multimodal_signals('data/PROCESSED EEG DATA', 'data/PROCESSED WATCH DATA')