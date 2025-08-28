import multiprocessing
import os
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator

from config import get_config
from dataset.coco_utils import setup_coco_person_dataset, register_datasets
from utils.setup import check_environment, setup_output_dirs

class PersonTrainer(DefaultTrainer):
    """Custom trainer for person detection"""
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        return COCOEvaluator(dataset_name, output_dir=output_folder)

def main():
    """Main training function"""
    print("🚀 Starting Person Detection Training")
    print("=" * 50)
    
    # Check environment
    check_environment()
    
    # Setup directories
    setup_output_dirs()
    
    # Setup dataset
    print("\n📊 Setting up dataset...")
    train_json, val_json, train_img_dir, val_img_dir = setup_coco_person_dataset(
        max_samples=500, split_ratio=0.9
    )
    
    # Register datasets
    register_datasets(train_json, train_img_dir, val_json, val_img_dir)
    
    # Get configuration
    print("\n⚙️  Loading configuration...")
    cfg = get_config()
    
    # Train
    print("\n🎯 Starting training...")
    trainer = PersonTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    
    print("\n✅ Training completed successfully!")
    print(f"📁 Model saved to: {cfg.OUTPUT_DIR}")

if __name__ == "__main__":
    # Required for Windows support
    multiprocessing.freeze_support()
    main()