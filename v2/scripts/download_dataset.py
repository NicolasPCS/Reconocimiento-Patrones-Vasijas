import os
from roboflow import Roboflow

API_KEY = "kh3NBFIq3Skn4hhKu8OJ"
WORKSPACE = "vasijas"
PROJECT = "ceramica-arica-6yubg"
VERSION = 3
FORMAT = "yolov11" # coco-segmentation, yolov11 

if API_KEY is None:
    raise RuntimeError("Missing roboflow API key")

rf = Roboflow(api_key=API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
dataset = project.version(VERSION).download(FORMAT)

print("Dataset downloaded at:", dataset.location)
print("YAML file:", dataset.location + "/data.yaml")