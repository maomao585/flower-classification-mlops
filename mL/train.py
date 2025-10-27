#!/usr/bin/env python3
"""简化训练脚本"""
import argparse
import sys
sys.path.append('..')

import mlflow
import torch
from app.src.data.data_loader import create_data_loaders
from app.src.model.cnn_model import create_model
from app.src.model.trainer import SimpleTrainer
from app.src.utils.config import config

def train_simple_model(data_version='v1', model_type='simple'):
    """简化训练函数"""
    print(f"训练模型: {model_type}, 数据版本: {data_version}")
    
    # 设置数据路径
    data_dir = config.get('data')[f'{data_version}_path']
    
    # 获取数据加载器
    train_loader, test_loader = create_data_loaders(
        str(data_dir),
        batch_size=config.get('data')['batch_size']
    )
    
    # 创建模型
    model = create_model(model_type, config.get('model')['num_classes'])
    
    # 设置训练器
    trainer = SimpleTrainer(model)
    
    # 简单训练循环
    epochs = config.get('model')['epochs']
    best_acc = 0
    
    for epoch in range(epochs):
        print(f'\nEpoch {epoch+1}/{epochs}')
        
        # 训练
        train_loss, train_acc = trainer.train_epoch(train_loader)
        
        # 评估
        test_acc = trainer.evaluate(test_loader)
        
        print(f'训练损失: {train_loss:.4f}, 训练准确率: {train_acc:.2f}%')
        print(f'测试准确率: {test_acc:.2f}%')
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            model_path = f"mL/registry/best_model_{data_version}.pth"
            trainer.save_model(model_path)
            print(f'✅ 保存最佳模型: {model_path}')
    
    print(f'\n🎯 最佳测试准确率: {best_acc:.2f}%')
    return best_acc

def main():
    parser = argparse.ArgumentParser(description='训练花卉分类模型')
    parser.add_argument('--data-version', choices=['v1', 'v2'], default='v1',
                       help='数据集版本')
    parser.add_argument('--model-type', choices=['simple'], default='simple',
                       help='模型类型')
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("🌻 花卉分类模型训练")
    print("=" * 50)
    
    train_simple_model(args.data_version, args.model_type)

if __name__ == '__main__':
    main()