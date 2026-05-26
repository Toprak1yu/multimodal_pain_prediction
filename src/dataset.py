# Aziz Toprak Yılmaz 2300007113 Elif Naz Akdora 2300003761
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class PhysioPainDataset(Dataset):
    def __init__(self, eeg_merged_path, watch_merged_path, survey_path, time_steps=100):
        print("Loading dataset...")
        self.time_steps = time_steps
        
        # 1. Anket Verisi ve Etiketler
        self.survey_df = pd.read_excel(survey_path)
        self.subject_ids = self.survey_df['id'].values
        self.labels = self._process_labels(self.survey_df)
        
        # 2. EEG Verisi (10 Frekans Bandı)
        self.eeg_df = pd.read_csv(eeg_merged_path)
        self.eeg_df.columns = self.eeg_df.columns.str.strip()
        self.eeg_features = ['Delta', 'Theta', 'Alpha1', 'Alpha2', 'Beta1', 'Beta2', 'Gamma1', 'Gamma2', 'Attention', 'Meditation']
        
        # 3. Watch Verisi
        self.watch_df = pd.read_csv(watch_merged_path)
        self.watch_df.columns = self.watch_df.columns.str.strip()

    def _process_labels(self, df):
        pain_column = 'Rate the severity of your pain (Likert scale) [How severe is your pain now?]'
        # Gerçek Öğrenme: 'Not severe at all' = 0 (Acı Yok), Diğerleri = 1 (Acı Var)
        return df[pain_column].apply(lambda x: 0 if x == 'Not severe at all' else 1).values

    def __len__(self):
        return len(self.subject_ids)

    def __getitem__(self, idx):
        raw_id = self.subject_ids[idx]
        
        # ID'yi 'S099' formatına çevirme (CSV dosyasındaki person_id ile eşleşmesi için)
        subject_id = f"S{int(raw_id):03d}" if str(raw_id).isnumeric() else str(raw_id)
        
        # ---------------------------------------------------------
        # GERÇEK EEG VERİSİNİ ÇEKME
        # ---------------------------------------------------------
        subject_eeg = self.eeg_df[self.eeg_df['person_id'] == subject_id][self.eeg_features].values
        
        # Her kişinin veri uzunluğu farklı olabilir, modeli standart 100 time_steps'e ayarlıyoruz
        if len(subject_eeg) >= self.time_steps:
            subject_eeg = subject_eeg[:self.time_steps, :] # İlk 100 adımı al
        elif len(subject_eeg) > 0:
            # Veri 100'den azsa sonunu sıfırlar
            padding = np.zeros((self.time_steps - len(subject_eeg), len(self.eeg_features)))
            subject_eeg = np.vstack((subject_eeg, padding))
        else:
            # O kişiye ait veri yoksa tamamen sıfır
            subject_eeg = np.zeros((self.time_steps, len(self.eeg_features)))
            
        # PyTorch kanal ve zaman formatını beklediği için Transpose işlemi (.T)
        eeg_tensor = torch.tensor(subject_eeg, dtype=torch.float32).T

        # ---------------------------------------------------------
        # GERÇEK WATCH VERİSİNİ ÇEKME
        # ---------------------------------------------------------
        watch_data = np.zeros(5)
        if self.watch_df is not None and 'person_id' in self.watch_df.columns:
            watch_numeric = self.watch_df.select_dtypes(include=[np.number]).columns.tolist()
            subject_watch = self.watch_df[self.watch_df['person_id'] == subject_id][watch_numeric].values
            
            if len(subject_watch) > 0:
                watch_data = subject_watch[0, :5] # İlk 5 numeric özelliği al
                if len(watch_data) < 5: # 5'ten az özellik varsa sonunu sıfırla 
                    watch_data = np.pad(watch_data, (0, 5 - len(watch_data)))

        watch_tensor = torch.tensor(watch_data, dtype=torch.float32)
        
        # ---------------------------------------------------------
        # ETİKET (LABEL)
        # ---------------------------------------------------------
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return eeg_tensor, watch_tensor, label_tensor