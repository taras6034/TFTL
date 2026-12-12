import runny
import os

model = runny.load_model()
dataset_loc = "dataset1"
errors_q = 0
for root, dirs, files in os.walk(dataset_loc):
    #print(dirs, files)
    for file in files:
        file_path = os.path.join(root, file)
        if root.replace(f"{dataset_loc}\\", "") not in runny.predict_image(file_path, model):
            print(file_path, runny.predict_image(file_path, model))
            errors_q += 1
print('\n', errors_q)