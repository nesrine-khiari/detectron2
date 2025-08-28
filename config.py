import os
from detectron2.config import get_cfg
from detectron2 import model_zoo

def get_config():
    """Get Detectron2 configuration for person detection training"""
    cfg = get_cfg()
    
    # Base configuration
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
    
    # Device configuration
    cfg.MODEL.DEVICE = "cpu"  # Change to "cuda" if you have GPU
    
    # Dataset configuration
    cfg.DATASETS.TRAIN = ("person_train",)
    cfg.DATASETS.TEST = ("person_val",)
    cfg.DATALOADER.NUM_WORKERS = 2
    
    # Model configuration
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml")
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1  # Only person class
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 128
    
    # Solver configuration
    cfg.SOLVER.IMS_PER_BATCH = 4
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 3000
    cfg.SOLVER.STEPS = []
    cfg.SOLVER.CHECKPOINT_PERIOD = 500
    
    # Evaluation configuration
    cfg.TEST.EVAL_PERIOD = 500
    cfg.OUTPUT_DIR = "./output_person_detectron2"
    
    # Create output directory
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    
    return cfg