# Handwritten Number Recognition

**A convolutional neural network that recognises handwritten digits, trained on MNIST with TensorFlow and Keras.**

The included model scores **99.02%** on the 10,000-image MNIST test set.

## Status

- ✅ Training script and trained model
- 🚧 Web app: planned. `app.py`, `templates/` and `static/` are placeholders

## Model

| Layer | Details |
|---|---|
| Input | 28 x 28 grayscale image |
| Convolution + max pooling | 32 filters, 3 x 3, ReLU |
| Convolution + max pooling | 64 filters, 3 x 3, ReLU |
| Dense | 128 units, ReLU |
| Output | 10 units, softmax (digits 0 to 9) |

225,034 parameters, trained for 5 epochs with the Adam optimizer.

## Train it yourself

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS or Linux
pip install -r requirements.txt
python train_model.py
```

MNIST downloads automatically. The script saves the model to `model/digit_model.keras`.

## Use the model

```python
import numpy as np
from tensorflow import keras

model = keras.models.load_model("model/digit_model.keras")
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

image = x_test[0].astype("float32") / 255.0
prediction = model.predict(image.reshape(1, 28, 28, 1))
print("Predicted:", np.argmax(prediction), "Actual:", y_test[0])
```

For your own photos, first convert them to 28 x 28 grayscale with a light digit on a dark background, as in MNIST.
