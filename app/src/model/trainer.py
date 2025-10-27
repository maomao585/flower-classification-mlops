import torch
import torch.nn as nn
from tqdm import tqdm

class SimpleTrainer:
    """简化训练器"""
    
    def __init__(self, model, device=None):
        self.model = model
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    def train_epoch(self, dataloader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc='Training')
        for images, labels in pbar:
            # 简化：将标签转换为索引
            if isinstance(labels[0], str):
                unique_labels = list(set(labels))
                label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
                labels = torch.tensor([label_to_idx[label] for label in labels])
            
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.3f}',
                'Acc': f'{100.*correct/total:.1f}%'
            })
        
        return total_loss / len(dataloader), 100. * correct / total
    
    def evaluate(self, dataloader):
        """评估模型"""
        self.model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in dataloader:
                if isinstance(labels[0], str):
                    unique_labels = list(set(labels))
                    label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
                    labels = torch.tensor([label_to_idx[label] for label in labels])
                
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return 100. * correct / total
    
    def save_model(self, path):
        """保存模型"""
        torch.save(self.model.state_dict(), path)
    
    def load_model(self, path):
        """加载模型"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))