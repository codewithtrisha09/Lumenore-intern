import argparse
from pathlib import Path
import joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score
from train_ml import paths, split, features
from generate_dataset import CLASSES
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); args=p.parse_args(); rows=split()[2] if args.synthetic else paths('dataset/real_test')
    if not rows or set(c for _,c in rows)!=set(CLASSES): raise SystemExit('Add labelled test images for all five classes first.')
    out=Path('results')/('synthetic' if args.synthetic else 'real'); out.mkdir(parents=True,exist_ok=True); X,y=features(rows); predictions={}
    for name in ['random_forest','svm']:
        path=Path(f'models/{name}.pkl')
        if path.exists(): predictions[name]=joblib.load(path).predict(X)
    if Path('models/mobilenet.keras').exists():
        import tensorflow as tf
        from train_cnn import dataset
        model=tf.keras.models.load_model('models/mobilenet.keras'); predictions['mobilenet']=np.array(CLASSES)[model.predict(dataset(rows),verbose=0).argmax(axis=1)]
    if not predictions: raise SystemExit('Train models first.')
    scores=[]
    for name,pred in predictions.items():
        report=classification_report(y,pred,labels=CLASSES,output_dict=True,zero_division=0); pd.DataFrame(report).T.to_csv(out/f'{name}_report.csv'); scores.append({'model':name,'accuracy':accuracy_score(y,pred),'macro_f1':report['macro avg']['f1-score']}); ConfusionMatrixDisplay.from_predictions(y,pred,labels=CLASSES,xticks_rotation=45); plt.tight_layout(); plt.savefig(out/f'{name}_confusion.png'); plt.close()
    table=pd.DataFrame(scores); table.to_csv(out/'comparison.csv',index=False);
    print(table.to_string(index=False))