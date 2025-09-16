from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint

# 1. Load MobileNetV2 without the top layer
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False  # Freeze the weights

# 2. Build the model
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification: Open vs Closed
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 3. Prepare the data
train_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    r"C:\Users\USER\Desktop\archive (22)\dataset_new\train",
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    classes=['Closed', 'Open']
)

test_data = test_datagen.flow_from_directory(
    r"C:\Users\USER\Desktop\archive (22)\dataset_new\test",
    target_size=(224,224),
    batch_size=32,
    class_mode='binary',
    classes=['Closed', 'Open']
)

# 4. Save the best model during training
checkpoint = ModelCheckpoint("drowsiness_model.keras", monitor="val_accuracy", save_best_only=True, mode="max")

# 5. Train the model
history = model.fit(train_data, validation_data=test_data, epochs=10, callbacks=[checkpoint])
