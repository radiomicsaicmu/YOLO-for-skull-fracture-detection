import os
import torch
import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm
from ultralytics import YOLO

# ---------------- CONFIGURATION ---------------- #
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
GPU_ID = 0
MODEL_PATH = 'checkpoints/detector/weights/best.pt'

DATA_DIR = "/workspace/clara-experiments/CLARA_EXT01/dataForSkullFractureTest"
CASELIST_CSV = '/home/Taned/detection/skull_fracture_test.csv'
OUTPUT_DIR = "./analysis"

# ------------------------------------------------ #
torch.cuda.set_device(GPU_ID)
model = YOLO(MODEL_PATH).to(DEVICE)
print(f"Loaded YOLO model from: {MODEL_PATH}")

# Load caselist
caselist = pd.read_csv(CASELIST_CSV)
if "Class" not in caselist.columns:
    caselist["Class"] = -1

folder_name = os.path.basename(DATA_DIR)
target_csv = os.path.join(OUTPUT_DIR, f"{folder_name}_analysis.csv")
os.makedirs(os.path.dirname(target_csv), exist_ok=True)

# ---------------- STATS INITIALIZATION ---------------- #
results_summary = []
no_bbox_patients = set()
correct, incorrect, missing = 0, 0, 0

# ---------------- PROCESSING LOOP ---------------- #
for _, row in tqdm(caselist.iterrows(), total=len(caselist), desc="Analyzing cases"):
    patient_id = str(row["PatientID"])
    nii_path = os.path.join(DATA_DIR, patient_id, f"{patient_id}_bonesWindow.nii.gz")

    if not os.path.exists(nii_path):
        missing += 1
        continue

    try:
        bone_img = nib.load(nii_path).get_fdata()
        print(f"processing patientID: {patient_id}")
    except Exception as e:
        print(f"Failed to load NIfTI for {patient_id}: {e}")
        missing += 1
        continue

    if bone_img.shape[0] > 600 or bone_img.shape[1] > 600:
        print(f"Skipping {patient_id}: large image size {bone_img.shape}")
        continue

    # Original Code too slow and consume a large of VRAM
    # # Convert 3D NIfTI to 3-channel slices
    # img_ser = []
    # for i in range(bone_img.shape[2]):
    #     img = np.zeros((bone_img.shape[0],bone_img.shape[1],3))
    #     img[...,0] = bone_img[...,i]
    #     img[...,1] = bone_img[...,i]
    #     img[...,2] = bone_img[...,i]
    #     img_ser.append(img)

    # # Run YOLO inference
    # detections = model(img_ser, verbose=False, device=GPU_ID)
    
    # Reduce memory consuming with inference frame by frame
    # Futher improvment, batch processing
    detections = []
    with torch.no_grad():
        for i in range(bone_img.shape[2]):
            img = np.zeros((bone_img.shape[0],bone_img.shape[1],3))
            img[...,0] = bone_img[...,i]
            img[...,1] = bone_img[...,i]
            img[...,2] = bone_img[...,i]
            det = model.predict(img, verbose=False, device=GPU_ID)
            detections.append(det[0])
            torch.cuda.empty_cache()

    detecttion_result = 0
    detecttion_gt = 0
    if row["Class"]==2:
        detecttion_gt = 2
    elif row["Class"]==-1:
        detecttion_gt = -1

    for det in detections:
        if len(det.boxes) > 0:
            detecttion_result = 2
            for box in det.boxes:
                results_summary.append([
                    patient_id,
                    detecttion_gt,
                    box.conf.detach().cpu().item(),
                    box.xywh.detach().cpu().numpy().tolist()
                ])
        else:
            no_bbox_patients.add(patient_id)

    if detecttion_result == detecttion_gt:
        correct += 1
    else:
        incorrect += 1

# ---------------- SUMMARY & SAVE ---------------- #
# Add patients with no bounding boxes
for pid in no_bbox_patients:
    results_summary.append([pid, -1, 0, 0])

analysis_df = pd.DataFrame(results_summary, columns=["PatientID", "label", "confidence", "bbox"])
analysis_df.to_csv(target_csv, index=False)

print("\n===== SUMMARY =====")
print(f"Missing cases: {missing}")
print(f"Correct detections: {correct}")
print(f"Incorrect detections: {incorrect}")
print(f"No bounding boxes: {len(no_bbox_patients)}")
print(f"Results saved to: {target_csv}")