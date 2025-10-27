import os
from pathlib import Path

class Config:
    """简化配置类"""
    
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent.parent.parent
        self.config = {
            'data': {
                'raw_path': self.base_dir / 'data' / 'raw',
                'v1_path': self.base_dir / 'data' / 'v1',
                'v2_path': self.base_dir / 'data' / 'v2',
                'image_size': (128, 128),
                'batch_size': 16
            },
            'model': {
                'num_classes': 5,
                'learning_rate': 0.001,
                'epochs': 3
            },
            'app': {
                'host': '0.0.0.0',
                'port': 8000
            }
        }
        self._setup_dirs()
    
    def _setup_dirs(self):
        """创建必要的目录"""
        for key in ['raw_path', 'v1_path', 'v2_path']:
            path = self.config['data'][key]
            path.mkdir(parents=True, exist_ok=True)
        
        (self.base_dir / 'mL' / 'registry').mkdir(parents=True, exist_ok=True)
        (self.base_dir / 'mL' / 'mlruns').mkdir(parents=True, exist_ok=True)
    
    def get(self, section, key=None):
        """获取配置值"""
        if key:
            return self.config.get(section, {}).get(key)
        return self.config.get(section, {})

config = Config()