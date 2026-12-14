import tensorflow as tf
from train_ml import split
from generate_dataset import CLASSES
from pathlib import Path
def dataset(rows,shuffle=False):
    ds=tf.data.Dataset.from_tensor_slices(([str(p) for p,c in rows],[CLASSES.index(c) for p,c in rows]))
    def load(p,y):
        im=tf.io.decode_image(tf.io.read_file(p),channels=3,expand_animations=False); im.set_shape([None,None,3]); return tf.image.resize(im,(224,224)),y
    if shuffle: ds=ds.shuffle(len(rows),seed=42)
    return ds.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)

if __name__=='__main__':
    tf.keras.utils.set_random_seed(42); train,val,_=split(); tr=dataset(train,True); va=dataset(val)
    base=tf.keras.applications.MobileNetV2(input_shape=(224,224,3),include_top=False,weights='imagenet'); base.trainable=False
    inputs=tf.keras.Input((224,224,3)); x=tf.keras.layers.Rescaling(1/127.5,offset=-1)(inputs); x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); outputs=tf.keras.layers.Dense(len(CLASSES),activation='softmax')(x); model=tf.keras.Model(inputs,outputs)
    model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy']); model.fit(tr,validation_data=va,epochs=5)
    base.trainable=True
    for layer in base.layers[:-20]: layer.trainable=False
    for layer in base.layers:
        if isinstance(layer,tf.keras.layers.BatchNormalization): layer.trainable=False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),loss='sparse_categorical_crossentropy',metrics=['accuracy']); model.fit(tr,validation_data=va,epochs=3); Path('models').mkdir(exist_ok=True); model.save('models/mobilenet.keras')
