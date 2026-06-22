import os
from keras.preprocessing import image
import numpy as np
from keras.models import Sequential, Model
from keras.layers import Dropout, Conv2D, Flatten, Dense, MaxPooling2D, BatchNormalization, GlobalAveragePooling2D
from keras.applications import MobileNetV2

def build_generator(directory, batch_size=32, target_size=(24,24), color_mode='grayscale'):
    """Creates a data generator for training or validation."""
    gen = image.ImageDataGenerator(rescale=1./255)
    return gen.flow_from_directory(
        directory,
        batch_size=batch_size,
        shuffle=True,
        color_mode=color_mode,
        class_mode='categorical',
        target_size=target_size
    )

# ==========================================
# 🧠 MODEL ARCHITECTURE FACTORY
# ==========================================

def build_vigilance_cnn(input_shape=(24, 24, 1)):
    """
    Model 1: The standard VigilanceCNN (Custom Architecture).
    Best balance of speed and accuracy for 24x24 grayscale images.
    """
    print("Building VigilanceCNN (Standard Custom Architecture)...")
    model = Sequential([
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling2D(pool_size=(1, 1)),
        
        Conv2D(32, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(1, 1)),
        
        Conv2D(64, (3, 3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D(pool_size=(1, 1)),
        Dropout(0.25),
        
        Flatten(),
        Dense(256, activation='relu'), 
        Dropout(0.5),
        Dense(2, activation='softmax')
    ])
    return model

def build_vigilance_micro(input_shape=(24, 24, 1)):
    """
    Model 2: VigilanceMicro (Ultra-Lightweight).
    A highly compressed, shallow network designed to run at maximum FPS on extremely weak CPUs.
    """
    print("Building VigilanceMicro (Ultra-Fast Shallow CNN)...")
    model = Sequential([
        Conv2D(16, kernel_size=(3, 3), activation='relu', input_shape=input_shape),
        MaxPooling2D(pool_size=(2, 2)),
        
        Conv2D(32, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        Flatten(),
        Dense(64, activation='relu'),
        Dense(2, activation='softmax')
    ])
    return model

def build_vigilance_mobilenet(input_shape=(96, 96, 3)):
    """
    Model 3: MobileNetV2 (State-of-the-Art Transfer Learning).
    Uses Google's pre-trained MobileNet weights. Requires RGB input (minimum 32x32, 96x96 recommended).
    Produces incredibly high accuracy but requires retraining the whole dataset in RGB.
    """
    print("Building VigilanceMobileNet (Google Transfer Learning)...")
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=input_shape)
    
    # Freeze the base model so we don't destroy the pre-trained features
    base_model.trainable = False 
    
    # Add custom classification head for Eye Open/Closed
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(2, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

# ==========================================
# 🚀 TRAINING PIPELINE
# ==========================================

if __name__ == '__main__':
    BATCH_SIZE = 32
    
    # ---------------------------------------------------------
    # CHOOSE YOUR MODEL HERE:
    # Options: 'standard', 'micro', 'mobilenet'
    # ---------------------------------------------------------
    SELECTED_MODEL = 'standard' 
    
    if SELECTED_MODEL == 'standard':
        TARGET_SIZE = (24, 24)
        COLOR_MODE = 'grayscale'
        model = build_vigilance_cnn()
    elif SELECTED_MODEL == 'micro':
        TARGET_SIZE = (24, 24)
        COLOR_MODE = 'grayscale'
        model = build_vigilance_micro()
    elif SELECTED_MODEL == 'mobilenet':
        # MobileNet requires larger RGB images
        TARGET_SIZE = (96, 96) 
        COLOR_MODE = 'rgb'
        model = build_vigilance_mobilenet()

    # Initialize generators
    print(f"Loading dataset in {COLOR_MODE} format at size {TARGET_SIZE}...")
    try:
        train_gen = build_generator('data/train', batch_size=BATCH_SIZE, target_size=TARGET_SIZE, color_mode=COLOR_MODE)
        valid_gen = build_generator('data/valid', batch_size=BATCH_SIZE, target_size=TARGET_SIZE, color_mode=COLOR_MODE)
        
        steps_per_epoch = len(train_gen.classes) // BATCH_SIZE
        validation_steps = len(valid_gen.classes) // BATCH_SIZE

        # Compile and Train
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        
        print("\n--- Starting Training ---")
        model.fit(
            train_gen, 
            validation_data=valid_gen, 
            epochs=15, 
            steps_per_epoch=steps_per_epoch, 
            validation_steps=validation_steps
        )

        # Save the model
        os.makedirs('models', exist_ok=True)
        model.save('models/cnncat2.h5', overwrite=True)
        print(f"\n{SELECTED_MODEL.capitalize()} model saved successfully as cnncat2.h5!")
        
    except FileNotFoundError:
        print("ERROR: Training data not found. Please ensure 'data/train' and 'data/valid' folders exist if you wish to train the model from scratch.")