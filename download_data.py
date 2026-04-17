import kagglehub

path = kagglehub.dataset_download(
    "lukpellant/droneflight-obs-avoidanceairsimrgbdepth10k-320x320"
)

print("Dataset path:", path)