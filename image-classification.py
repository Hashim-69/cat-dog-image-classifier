# Step 1: Install libraries
# pip install tensorflow numpy matplotlib pillow

# Step 2: Import libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# Step 3: Load dataset (using CIFAR-10 subset for simplicity)
# CIFAR-10 has 10 classes, we'll focus on cat (class 3) and dog (class 5)
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()

# Filter for only cats (3) and dogs (5)
train_filter = np.where((y_train == 3) | (y_train == 5))
test_filter = np.where((y_test == 3) | (y_test == 5))

X_train = X_train[train_filter[0]]
y_train = y_train[train_filter[0]]
X_test = X_test[test_filter[0]]
y_test = y_test[test_filter[0]]

# Convert labels: cat=0, dog=1
y_train = (y_train == 5).astype(int)
y_test = (y_test == 5).astype(int)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Step 4: Visualize samples
class_names = ['Cat', 'Dog']
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(X_train[i])
    plt.title(class_names[y_train[i][0]])
    plt.axis('off')
plt.tight_layout()
plt.show()

# Step 5: Normalize pixel values
X_train = X_train / 255.0
X_test = X_test / 255.0

# Step 6: Build CNN model
model = keras.Sequential([
    # First Convolutional Block
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    
    # Second Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Third Convolutional Block
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    # Flatten and Dense Layers
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')  # Binary classification
])

# Step 7: Compile model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Step 8: Data augmentation (optional but helpful)
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

# Step 9: Train the model
print("\nTraining CNN...")
history = model.fit(
    X_train, y_train,
    epochs=20,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# Step 10: Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy*100:.2f}%")

# Step 11: Visualize predictions
predictions = model.predict(X_test[:10])

plt.figure(figsize=(15, 6))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(X_test[i])
    pred_class = 'Dog' if predictions[i] > 0.5 else 'Cat'
    true_class = class_names[y_test[i][0]]
    color = 'green' if pred_class == true_class else 'red'
    plt.title(f"Pred: {pred_class}\nTrue: {true_class}", color=color)
    plt.axis('off')
plt.tight_layout()
plt.show()

# Step 12: Plot training history
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training')
plt.plot(history.history['val_accuracy'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.title('Accuracy over Epochs')

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training')
plt.plot(history.history['val_loss'], label='Validation')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss over Epochs')
plt.tight_layout()
plt.show()