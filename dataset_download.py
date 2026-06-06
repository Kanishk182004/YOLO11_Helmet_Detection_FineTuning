import kagglehub

path = kagglehub.dataset_download(
    "andrewmvd/helmet-detection"
)

print(path)