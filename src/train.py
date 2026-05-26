# Aziz Toprak Yılmaz 2300007113 Elif Naz Akdora 2300003761
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from model import MultimodalPainModel
from dataset import PhysioPainDataset

def train_final_model():
    # 1. Veri Setini Yükleme
    dataset = PhysioPainDataset(
        eeg_merged_path='data/PROCESSED EEG DATA/combined/Merged dataset/merged_pain_eeg_4Hz.csv',
        watch_merged_path='data/PROCESSED WATCH DATA/combined/combined_all_data/all_watch_data_4hz.csv', 
        survey_path='data/SURVEY DATA/survey_answers_en.xlsx'
    )
    
    # 2. Veriyi Train (%80) ve Validation (%20) Olarak Bölme
    dataset_size = len(dataset)
    train_size = int(0.8 * dataset_size)
    val_size = dataset_size - train_size
    
    # Her çalıştırmada aynı kişilerin teste ayrılması için sabit bir seed (42) veriyoruz
    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)

    # 3. DataLoader'ları Oluşturma
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False) # Validation verisi karıştırılmaz

    # 4. Model ve Optimizasyon Tanımları
    model = MultimodalPainModel(num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print(f"All Data: {dataset_size} | Training: {train_size} | Validation: {val_size}")
    print("Model Training & Validation Starting...\n" + "="*60)
    
    epochs = 15 
    best_val_loss = float('inf') # En iyi modeli takip etmek için

    for epoch in range(epochs):
        # -----------------------------------
        # EĞİTİM AŞAMASI
        # -----------------------------------
        model.train() # Modeli eğitim moduna alma
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for eeg_batch, watch_batch, labels_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(eeg_batch, watch_batch)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels_batch.size(0)
            train_correct += (predicted == labels_batch).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total

        # -----------------------------------
        # DOĞRULAMA (VALIDATION) AŞAMASI
        # -----------------------------------
        model.eval() # Modeli test moduna alma
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad(): # Gradyan hesaplamasını kapatma
            for eeg_batch, watch_batch, labels_batch in val_loader:
                outputs = model(eeg_batch, watch_batch)
                loss = criterion(outputs, labels_batch)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels_batch.size(0)
                val_correct += (predicted == labels_batch).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * val_correct / val_total

        # Sonuçlar
        print(f"Epoch [{epoch+1:02d}/{epochs}] | "
              f"Train Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}% | "
              f"Val Loss: {avg_val_loss:.4f}, Acc: {val_acc:.2f}%")

        # Early Stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_multimodal_pain_model.pth')

    print("="*60)
    print("Training completed. The best model was saved as 'best_multimodal_pain_model.pth'.")

if __name__ == "__main__":
    train_final_model()