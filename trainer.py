# trainer.py (very simplified)
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping
import numpy as np
# load model
model = load_model("model/latest.h5")
# gather new labeled samples from DB / label-studio export
X_new, y_new = load_new_labeled()  # implement
# small replay buffer
X_replay, y_replay = load_replay_samples(k=200)
# mix
X = np.concatenate([X_new, X_replay])
y = np.concatenate([y_new, y_replay])
# fine-tune
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['acc'])
es = EarlyStopping(patience=3, restore_best_weights=True)
model.fit(X, y, epochs=10, batch_size=32, callbacks=[es], validation_split=0.1)
model.save("model/latest.h5")
