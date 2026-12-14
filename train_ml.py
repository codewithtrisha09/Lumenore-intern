from pathlib import Path
import cv2
import joblib
import numpy as np
import time
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feature_extraction import extract
from generate_dataset import CLASSES

def paths(root):
    return [(p, c) for c in CLASSES for p in sorted((Path(root) / c).glob('*'))if p.suffix.lower() in ['.png', '.jpg', '.jpeg', '.webp']]

def split():
    rows = paths('dataset/synthetic')
    print(f"Total images found: {len(rows)}", flush=True)
    if not rows:
        raise ValueError("No images found. Check dataset/synthetic folder.")
    train, test = train_test_split(rows,test_size=0.1,random_state=42,stratify=[c for p, c in rows])
    train, val = train_test_split(train, test_size=1/9,random_state=42,stratify=[c for p, c in train])
    return train, val, test

def features(rows):
    X = []
    y = []
    total = len(rows)
    for i, (p, c) in enumerate(rows):
        img = cv2.imread(str(p))
        if img is None:
            raise ValueError(f"Cannot read image: {p}")
        X.append(extract(img))
        y.append(c)
        if (i + 1) % 50 == 0 or i + 1 == total:
            print( f"Processed {i + 1}/{total} images " f"({(i + 1) / total * 100:.1f}%)",flush=True)
    return np.array(X), np.array(y)
if __name__ == '__main__':
    start = time.time()
    print("Starting ML training...", flush=True)
    train, val, test = split()
    print(f"Training images: {len(train)}")
    print(f"Validation images: {len(val)}")
    print(f"Testing images: {len(test)}")
    print("\nExtracting training features...")
    X, y = features(train)
    print("\nExtracting validation features...")
    V, v = features(val)
    print(f"\nTraining feature shape: {X.shape}")
    Path('models').mkdir(exist_ok=True)
    models = [('random_forest',
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                n_jobs=-1
            )),
        
        (
            'svm',
            make_pipeline(
                StandardScaler(),
                SVC(
                    probability=True,
                    random_state=42
                )))]
    for name, model in models:
        print(f"\nTraining {name}...", flush=True)
        model.fit(X, y)
        accuracy = model.score(V, v)
        print(f"{name} validation accuracy: {accuracy * 100:.2f}%")
        joblib.dump(model, f'models/{name}.pkl')
        print(f"Model saved: models/{name}.pkl")
    print("\nAll models trained successfully!")
    print(f"Total time: {(time.time() - start) / 60:.2f} minutes")