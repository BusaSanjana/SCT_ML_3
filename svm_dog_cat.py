import os
import cv2
import numpy as np

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================
# SETTINGS
# ==========================

DATASET_PATH = "train/train"      # Change to "train" if required
IMAGE_SIZE = 64
MAX_IMAGES = 2000

images = []
labels = []

print("Loading Images...")

files = os.listdir(DATASET_PATH)

# Shuffle files
np.random.seed(42)
np.random.shuffle(files)

count = 0

for filename in files:

    if count >= MAX_IMAGES:
        break

    img_path = os.path.join(DATASET_PATH, filename)

    if not os.path.isfile(img_path):
        continue

    image = cv2.imread(img_path)

    if image is None:
        continue

    # Resize
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

    # Convert to Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Extract HOG Features
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    images.append(features)

    if filename.startswith("cat"):
        labels.append(0)
    else:
        labels.append(1)

    count += 1

print("\nImages Loaded :", len(images))

X = np.array(images)
y = np.array(labels)

print("Feature Shape :", X.shape)

print("Unique Labels :", np.unique(y))
print("Cats :", np.sum(y == 0))
print("Dogs :", np.sum(y == 1))

# ==========================
# Split Dataset
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# ==========================
# Feature Scaling
# ==========================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ==========================
# Train SVM
# ==========================

print("\nTraining SVM...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

model.fit(X_train, y_train)

print("Training Completed!")

# ==========================
# Prediction
# ==========================

predictions = model.predict(X_test)

# ==========================
# Evaluation
# ==========================

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy :", round(accuracy * 100, 2), "%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report")
print(classification_report(y_test, predictions))