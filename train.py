import os

epochs = 1000
batch_size = 32
image_size = 512
device = 0
data_path = 'path to yaml'

model_8n = 'yolov8n.pt'
model_8s = 'yolov8s.pt'
model_8m = 'yolov8m.pt'
model_8l = 'yolov8l.pt'
model_8x = 'yolov8x.pt'

scratch_8n = 'yolov8n.yaml'
scratch_8s = 'yolov8s.yaml'
scratch_8m = 'yolov8m.yaml'
scratch_8l = 'yolov8l.yaml'
scratch_8x = 'yolov8x.yaml'

project_name = "project_name"

os.system(f'yolo task=detect mode=train model={model_8n} data={data_path} epochs={epochs} batch={batch_size}\
           imgsz={image_size} plots=True device={device} project={project_name} name=size_n patience=0\
            exist_ok single_cls')

os.system(f'yolo task=detect mode=train model={model_8s} data={data_path} epochs={epochs} batch={batch_size}\
           imgsz={image_size} plots=True device={device} project={project_name} name=size_s patience=0\
            exist_ok single_cls')

os.system(f'yolo task=detect mode=train model={model_8m} data={data_path} epochs={epochs} batch={batch_size}\
           imgsz={image_size} plots=True device={device} project={project_name} name=size_m patience=0\
            exist_ok single_cls')

os.system(f'yolo task=detect mode=train model={model_8x} data={data_path} epochs={epochs} batch={batch_size}\
           imgsz={image_size} plots=True device={device} project={project_name} name=size_x patience=0\
            exist_ok single_cls')