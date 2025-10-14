# Development and validation of deep learning model for automatic detection of depressed skull fractures from CT scans

# Clone Ultraalytics YOLOv8
```bash
git clone https://github.com/ultralytics/ultralytics.git
```

# Create a virtual environment
```bash
conda create -n skull_detection python=3.10
conda activate skull_detection
```

# Install dependencies with editable mode
```bash
pip install -e ./ultralytics
pip install -r requirements.txt
```

# Load checkpoint
> [!NOTE]
> preriquisites: you may need to install huggingface_hub by using:
```bash
pip install -U "huggingface_hub[cli]"
```
```bash
bash utils/load_model_weights.sh
```

## Data Preprocessing

1. Run the preprocessing steps in: `preprocess/data_preprocessing.ipynb`
2. Then perform manual data splitting using: `preprocess/manual_splitting_data.ipynb`

# Change defualt hyperarameters  in `ultralytics/ultralytics/cfg/default.yaml`
| Parameter   | Default Value | Description                                       |
|-------------|---------------|---------------------------------------------------|
| `hsv_h`     | 0.0           | image HSV-Hue augmentation (fraction)             |
| `hsv_s`     | 0.0           | image HSV-Saturation augmentation (fraction)      |
| `hsv_v`     | 0.0           | image HSV-Value augmentation (fraction)           |
| `degrees`   | 20.0          | image rotation (+/- deg)                          |
| `translate` | 0.0           | image translation (+/- fraction)                  |
| `flipud`    | 0.5           | image flip up-down (probability)                  |
| `fliplr`    | 0.5           | image flip left-right (probability)               |
| `mosaic`    | 0.0           | image mosaic (probability)                        |

# Training
```bash
python train.py
```

# Inference
```bash
python inference.py
```