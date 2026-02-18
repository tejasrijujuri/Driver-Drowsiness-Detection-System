import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# PARAMETERS
img_size = (224, 224)
batch_size = 32
epochs = 10  # You can increase after confirming it's stable
num_classes = 3  # sunglasses, with_glasses, without_glasses

# 1. DATA AUGMENTATION
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    brightness_range=[0.8, 1.2],
    zoom_range=0.2,
    horizontal_flip=True
)

valid_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    'dataset/train',
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

print(train_generator.class_indices)

valid_generator = valid_datagen.flow_from_directory(
    'dataset/validation',
    target_size=img_size,
    batch_size=batch_size,
    class_mode='categorical'
)

# 2. LOAD BASE MODEL (MOBILENETV2)
base_model = MobileNetV2(
    input_shape=img_size + (3,),
    include_top=False,
    weights='imagenet'
)

# 3. FREEZE BASE MODEL LAYERS (so only new layers train initially)
base_model.trainable = False

# 4. ADD CUSTOM CLASSIFICATION HEAD
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# 5. COMPILE MODEL
model.compile(
    optimizer=Adam(learning_rate=0.0005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

# 6. TRAIN MODEL (Stage 1: Only top layers)
history = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=epochs,
    callbacks=[early_stop]
)

# 7. UNFREEZE some base layers for fine-tuning (optional stage 2)
base_model.trainable = True

# Optionally freeze first N layers if desired:
# for layer in base_model.layers[:100]:
#     layer.trainable = False

model.compile(
    optimizer=Adam(learning_rate=1e-5),  # Lower LR for fine-tuning
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Fine-tune
fine_tune_epochs = 10
history_fine = model.fit(
    train_generator,
    validation_data=valid_generator,
    epochs=fine_tune_epochs
)\

# 8. SAVE MODEL
model.save('mobilenetv2_glasses_model.h5')
print("✅ MobileNetV2 model saved successfully!")
