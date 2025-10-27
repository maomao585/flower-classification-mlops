#!/usr/bin/env python3
"""简化数据管道"""
import os
import json
from pathlib import Path
from PIL import Image
import shutil

def create_sample_data():
    """创建示例数据"""
    classes = ['daisy', 'rose', 'sunflower', 'tulip', 'dandelion']
    
    # 创建原始数据
    raw_dir = Path('data/raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    
    for class_name in classes:
        class_dir = raw_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # 创建简单的彩色图像作为示例
        for i in range(5):
            # 创建不同颜色的图像
            color = (50 + i * 40, 100 + i * 30, 150 + i * 20)
            img = Image.new('RGB', (100, 100), color=color)
            img.save(class_dir / f'sample_{i}.jpg')
    
    print(f"✅ 创建示例数据，包含 {len(classes)} 个类别")

def create_dataset_v1():
    """创建数据集版本v1"""
    v1_dir = Path('data/v1')
    v1_dir.mkdir(parents=True, exist_ok=True)
    
    # 从原始数据复制
    raw_dir = Path('data/raw')
    if raw_dir.exists():
        for class_name in os.listdir(raw_dir):
            class_dir = raw_dir / class_name
            if class_dir.is_dir():
                dest_dir = v1_dir / class_name
                dest_dir.mkdir(exist_ok=True)
                
                for img_file in class_dir.glob('*.jpg'):
                    shutil.copy2(img_file, dest_dir)
    
    # 保存数据集信息
    info = {
        "version": "v1",
        "description": "基础数据集",
        "num_classes": len([d for d in v1_dir.iterdir() if d.is_dir()]),
        "total_images": sum(len(list(d.iterdir())) for d in v1_dir.iterdir() if d.is_dir())
    }
    
    with open(v1_dir / 'dataset_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"✅ 创建数据集 v1: {info}")

def create_dataset_v2():
    """创建数据集版本v2 - 增强版本"""
    v2_dir = Path('data/v2')
    v2_dir.mkdir(parents=True, exist_ok=True)
    
    raw_dir = Path('data/raw')
    if raw_dir.exists():
        for class_name in os.listdir(raw_dir):
            class_dir = raw_dir / class_name
            if class_dir.is_dir():
                dest_dir = v2_dir / class_name
                dest_dir.mkdir(exist_ok=True)
                
                for img_file in class_dir.glob('*.jpg'):
                    # 复制原始图像
                    shutil.copy2(img_file, dest_dir / f"orig_{img_file.name}")
                    
                    # 创建翻转版本
                    img = Image.open(img_file)
                    flipped = img.transpose(Image.FLIP_LEFT_RIGHT)
                    flipped.save(dest_dir / f"flip_{img_file.name}")
    
    # 保存数据集信息
    info = {
        "version": "v2", 
        "description": "增强数据集（包含翻转增强）",
        "num_classes": len([d for d in v2_dir.iterdir() if d.is_dir()]),
        "total_images": sum(len(list(d.iterdir())) for d in v2_dir.iterdir() if d.is_dir()),
        "augmentation": "horizontal_flip"
    }
    
    with open(v2_dir / 'dataset_info.json', 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"✅ 创建数据集 v2: {info}")

def main():
    """主函数"""
    print("🚀 开始数据管道处理...")
    
    create_sample_data()
    create_dataset_v1() 
    create_dataset_v2()
    
    print("🎉 数据管道处理完成！")

if __name__ == '__main__':
    main()