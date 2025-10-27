from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from torchvision import transforms

# 导入项目模块
import sys
sys.path.append('src')
from src.model.cnn_model import create_model
from src.utils.config import config

app = FastAPI(
    title="花卉分类API",
    description="简化版花卉图像分类服务",
    version="1.0.0"
)

# 全局变量
model = None
class_names = ['daisy', 'rose', 'sunflower', 'tulip', 'dandelion']

def load_model():
    """加载模型"""
    global model
    try:
        model = create_model('simple', len(class_names))
        model_path = config.base_dir / 'mL' / 'registry' / 'best_model_v1.pth'
        
        if model_path.exists():
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            print("✅ 模型加载成功")
        else:
            print("⚠️  使用未训练的模型")
        
        model.eval()
        return True
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return False

def preprocess_image(image_bytes):
    """预处理图像"""
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        return transform(image).unsqueeze(0)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"图像处理失败: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """应用启动事件"""
    print("启动花卉分类API服务...")
    load_model()

@app.get("/")
async def root():
    """根端点"""
    return {
        "message": "花卉分类API服务",
        "status": "运行中",
        "model_loaded": model is not None
    }

@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """预测端点"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="请上传图像文件")
    
    try:
        # 读取和预处理图像
        image_bytes = await file.read()
        input_tensor = preprocess_image(image_bytes)
        
        # 预测
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # 返回结果
        class_id = predicted.item()
        class_name = class_names[class_id] if class_id < len(class_names) else "未知"
        
        return {
            "predicted_class": class_name,
            "confidence": round(confidence.item(), 4),
            "all_classes": class_names
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"预测失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)