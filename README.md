# Person Detection Training with Detectron2

This project provides a streamlined pipeline for training a person detection model using Detectron2 on the COCO dataset.

## Features

- 🔍 **Person-only training**: Focuses only on the "person" class from COCO dataset
- 📊 **Automatic dataset preparation**: Uses FiftyOne to filter and prepare COCO data
- ⚡ **Easy configuration**: Simple configuration system for training parameters
- 📈 **Training monitoring**: Built-in evaluation and checkpointing
- 🖥️ **CPU/GPU support**: Works on both CPU and GPU environments

## Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd detectron2-person-training