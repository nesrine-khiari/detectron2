import torch
import detectron2

def check_environment():
    """Check if required packages are installed and environment is set up correctly"""
    print("🔍 Checking environment...")
    
    # Check PyTorch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Check Detectron2
    print(f"Detectron2 version: {detectron2.__version__}")
    
    # Check FiftyOne
    try:
        import fiftyone as fo
        print(f"FiftyOne version: {fo.__version__}")
    except ImportError:
        print("❌ FiftyOne not installed. Please install with: pip install fiftyone")
    
    print("✅ Environment check completed")

def setup_output_dirs():
    """Create necessary output directories"""
    import os
    directories = [
        "./output_person_detectron2",
        "./person_coco_dataset",
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")