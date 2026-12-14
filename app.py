from pathlib import Path
import streamlit as st
import cv2, numpy as np, joblib
from feature_extraction import extract
from generate_dataset import CLASSES

st.title('Chart Type Classification')
st.caption('Upload a cropped image containing one chart or KPI/table')
models = {n: Path(f'models/{n}.pkl') for n in ['random_forest', 'svm']}; models['mobilenet'] = Path('models/mobilenet.keras'); available = [n for n, p in models.items() if p.exists()]
if not available: st.warning('Train a model first'); st.stop()
name = st.selectbox('Model', available); file = st.file_uploader('Chart Image', type=['png', 'jpg', 'jpeg', 'webp'])

@st.cache_resource
def load(name):
    if name == 'mobilenet': import tensorflow as tf; return tf.keras.models.load_model(models[name])
    return joblib.load(models[name])

if file:
    im = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if im is None: st.error('Invalid Image'); st.stop()
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB); st.image(rgb); model = load(name)
    if name == 'mobilenet': import tensorflow as tf; probs = model.predict(tf.image.resize(rgb, (224, 224))[None, ...], verbose=0)[0]; labels = CLASSES
    else: probs = model.predict_proba([extract(im)])[0]; labels = model.classes_
    i = int(np.argmax(probs)); st.success(f'Prediction: {labels[i]}'); st.metric('Model Confidence', f'{probs[i]:.1%}'); st.bar_chart(dict(zip(labels, map(float, probs))));
st.markdown("---")
st.markdown(""" <div style="text-align:center;color:gray;"> Developed by <b> Trisha Shetty (ML Intern-Netlink)</b> </div>
""",unsafe_allow_html=True)
