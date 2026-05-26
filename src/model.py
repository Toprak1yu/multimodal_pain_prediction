# Aziz Toprak Yılmaz 2300007113 Elif Naz Akdora 2300003761
import torch
import torch.nn as nn

class MultimodalPainModel(nn.Module):
    def __init__(self, num_classes=2):
        super(MultimodalPainModel, self).__init__()
        
        # 10 Kanal EEG Verisi için CNN Encoder
        self.eeg_encoder = nn.Sequential(
            nn.Conv1d(in_channels=10, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(64 * 25, 128), 
            nn.ReLU()
        )
        
        # 5 Kanal Watch Verisi için MLP Encoder
        self.watch_encoder = nn.Sequential(
            nn.Linear(in_features=5, out_features=32),
            nn.ReLU(),
            nn.Linear(in_features=32, out_features=64),
            nn.ReLU()
        )
        
        # Özellik Füzyonu ve Sınıflandırma Katmanları
        self.fc_layers = nn.Sequential(
            nn.Linear(128 + 64, 128), # EEG(128) + Watch(64) = 192 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes) # Çıkış: 2 sınıf (Acı Yok, Acı Var)
        )
        
    def forward(self, eeg_data, watch_data):
        # Encoders
        eeg_features = self.eeg_encoder(eeg_data)
        watch_features = self.watch_encoder(watch_data)
        
        # Füzyon
        fused_features = torch.cat((eeg_features, watch_features), dim=1)
        
        # Sınıflandırma
        output = self.fc_layers(fused_features)
        return output