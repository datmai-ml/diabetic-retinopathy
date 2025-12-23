import cv2
import os
import numpy as np
from tqdm import tqdm
import pandas as pd

# function to crop out black borders based on gray threshold
def crop_image_from_gray(img, tol=7):
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray_img > tol
        if mask.any():
            img = img[np.ix_(mask.any(1), mask.any(0))]
        return img

# function to apply circular mask to focus on retinal area
def apply_circle_mask(img, size):
    mask = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.circle(mask, (size // 2, size // 2), int(size / 2), (255, 255, 255), thickness=-1)
    img = cv2.bitwise_and(img, mask)
    return img

# ben Graham's illumination correction
def ben_illumination_correction(img, sigmaX=10):
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), sigmaX), -4, 128)
    return img

def preprocess_images(input_dir, output_dir, csv_file, target_size=(256, 256), sigmaX=10):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_file)
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_name = row['id_code'] + '.png'
        img_path = os.path.join(input_dir, img_name)
        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        image = crop_image_from_gray(image)
        
        image = cv2.resize(image, target_size)
        
        image = apply_circle_mask(image, target_size[0])
        
        image = ben_illumination_correction(image, sigmaX=sigmaX)
        
        image = crop_image_from_gray(image)
        
        output_path = os.path.join(output_dir, img_name)
        cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    preprocess_images('test_images', 'preprocessed_test_images', 'test.csv')
    print("Preprocessing complete. Images saved to 'preprocessed_train_images/'.")