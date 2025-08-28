import fiftyone as fo
import fiftyone.zoo as foz
import os
from detectron2.data.datasets import register_coco_instances
from detectron2.data import DatasetCatalog, MetadataCatalog

def setup_coco_person_dataset(max_samples=500, split_ratio=0.9):
    """
    Setup COCO dataset with only person class
    
    Args:
        max_samples: Maximum number of samples to use
        split_ratio: Ratio for train/validation split
    
    Returns:
        tuple: (train_json_path, val_json_path, train_img_dir, val_img_dir)
    """
    # Load COCO with only "person" class
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="train",
        label_types=["detections"],
        classes=["person"],
        max_samples=max_samples,
        dataset_name="coco_person_train",
        only_matching=True  # Only get images with at least one person
    )

    # Verify we have samples
    if len(dataset) == 0:
        raise ValueError("No samples with 'person' class found in the dataset")

    # Split train/val
    dataset.shuffle(seed=42)
    num_samples = len(dataset)
    train_view = dataset[:int(split_ratio * num_samples)]
    val_view = dataset[int((1 - split_ratio) * num_samples):]

    # Export directory
    export_dir = "person_coco_dataset"
    os.makedirs(export_dir, exist_ok=True)

    # Export train
    train_export_dir = os.path.join(export_dir, "train")
    train_view.export(
        export_dir=train_export_dir,
        dataset_type=fo.types.COCODetectionDataset,
        label_field="ground_truth",
        classes=["person"],
    )

    # Export val
    val_export_dir = os.path.join(export_dir, "val")
    val_view.export(
        export_dir=val_export_dir,
        dataset_type=fo.types.COCODetectionDataset,
        label_field="ground_truth",
        classes=["person"],
    )

    # Paths
    train_json = os.path.join(train_export_dir, "labels.json")
    val_json = os.path.join(val_export_dir, "labels.json")
    train_img_dir = os.path.join(train_export_dir, "data")
    val_img_dir = os.path.join(val_export_dir, "data")

    return train_json, val_json, train_img_dir, val_img_dir

def register_datasets(train_json, train_img_dir, val_json, val_img_dir):
    """Register datasets with Detectron2"""
    # Remove existing registrations if any
    for name in ["person_train", "person_val"]:
        if name in DatasetCatalog.list():
            DatasetCatalog.remove(name)
        if name in MetadataCatalog.list():
            MetadataCatalog.remove(name)

    # Register new datasets
    register_coco_instances("person_train", {}, train_json, train_img_dir)
    register_coco_instances("person_val", {}, val_json, val_img_dir)
    
    print("✅ Datasets registered successfully")
    print(f"   - Training samples: {len(DatasetCatalog.get('person_train'))}")
    print(f"   - Validation samples: {len(DatasetCatalog.get('person_val'))}")