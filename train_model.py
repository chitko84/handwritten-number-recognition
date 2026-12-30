# ============================================
# Handwritten Number Recognition
# CNN Model Training
# ============================================

import tensorflow as tf
from tensorflow import keras
import numpy as np


def main():

    print("=" * 50)
    print("Handwritten Number Recognition")
    print("CNN Training Program")
    print("=" * 50)

    # ============================================
    # TensorFlow Version
    # ============================================

    print("\nTensorFlow version:", tf.__version__)


    # ============================================
    # Step 4: Load MNIST Dataset
    # ============================================

    print("\nLoading MNIST dataset...")

    (x_train, y_train), (x_test, y_test) = \
        keras.datasets.mnist.load_data()

    print("MNIST dataset loaded successfully!")

    print("\nTraining images shape:", x_train.shape)
    print("Training labels shape:", y_train.shape)

    print("Testing images shape:", x_test.shape)
    print("Testing labels shape:", y_test.shape)

    print("\nFirst training label:", y_train[0])


    # ============================================
    # Step 5A: Normalize Images
    # ============================================

    print("\nNormalizing images...")

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    print("Images normalized successfully!")


    # ============================================
    # Step 5B: Add Channel Dimension
    # ============================================

    x_train = np.expand_dims(x_train, axis=-1)
    x_test = np.expand_dims(x_test, axis=-1)

    print("\nNew training image shape:", x_train.shape)
    print("New testing image shape:", x_test.shape)


    # ============================================
    # Step 5C: Build CNN Model
    # ============================================

    print("\nBuilding CNN model...")

    model = keras.Sequential([

        # Input layer
        # MNIST images are 28 x 28 grayscale images
        keras.Input(shape=(28, 28, 1)),

        # First convolution layer
        keras.layers.Conv2D(
            32,
            kernel_size=(3, 3),
            activation="relu"
        ),

        # Reduce dimensions
        keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Second convolution layer
        keras.layers.Conv2D(
            64,
            kernel_size=(3, 3),
            activation="relu"
        ),

        # Reduce dimensions again
        keras.layers.MaxPooling2D(
            pool_size=(2, 2)
        ),

        # Convert feature maps into one-dimensional vector
        keras.layers.Flatten(),

        # Fully connected layer
        keras.layers.Dense(
            128,
            activation="relu"
        ),

        # Output layer
        # 10 neurons = digits 0 to 9
        keras.layers.Dense(
            10,
            activation="softmax"
        )
    ])


    # ============================================
    # Compile Model
    # ============================================

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("CNN model created successfully!")

    print("\nCNN Model Architecture:\n")

    model.summary()


    # ============================================
    # Step 6: Train CNN Model
    # ============================================

    print("\n" + "=" * 50)
    print("Starting CNN Training")
    print("=" * 50)

    history = model.fit(
        x_train,
        y_train,
        epochs=5,
        batch_size=64,
        validation_split=0.1
    )

    print("\nTraining completed successfully!")


    # ============================================
    # Step 7A: Evaluate Model
    # ============================================

    print("\n" + "=" * 50)
    print("Evaluating model on test dataset")
    print("=" * 50)

    test_loss, test_accuracy = model.evaluate(
        x_test,
        y_test,
        verbose=1
    )

    print("\nTest Loss:", test_loss)
    print("Test Accuracy:", test_accuracy)
    print(f"Test Accuracy Percentage: {test_accuracy * 100:.2f}%")


    # ============================================
    # Step 7B: Save Model
    # ============================================

    print("\n" + "=" * 50)
    print("Saving trained model")
    print("=" * 50)

    model.save("model/digit_model.keras")

    print("\nModel saved successfully!")
    print("Location: model/digit_model.keras")


    # ============================================
    # Finished
    # ============================================

    print("\n" + "=" * 50)
    print("DAY 1 TRAINING COMPLETED")
    print("=" * 50)


if __name__ == "__main__":
    main()