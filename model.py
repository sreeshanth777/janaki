"""
Zenith Farms - Soil Classification AI
Model Architecture with Transfer Learning
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model, regularizers
from tensorflow.keras.applications import (
    EfficientNetB3,
    EfficientNetB0,
    ResNet50,
    MobileNetV2,
    InceptionV3,
    Xception
)
from typing import Tuple, Optional
import config


def create_model(
    architecture: str = None,
    input_shape: Tuple[int, int, int] = None,
    num_classes: int = None,
    freeze_base: bool = True,
    dropout_rate: float = None,
    l2_reg: float = None
) -> Model:
    """
    Create a soil classification model with transfer learning
    
    Args:
        architecture: Model architecture ('efficientnet', 'resnet50', 'mobilenet', 'custom_cnn')
        input_shape: Input image shape (height, width, channels)
        num_classes: Number of output classes
        freeze_base: Whether to freeze base model layers
        dropout_rate: Dropout rate for regularization
        l2_reg: L2 regularization factor
    
    Returns:
        Compiled Keras model
    """
    
    # Use config defaults if not specified
    architecture = architecture or config.MODEL_ARCHITECTURE
    input_shape = input_shape or config.INPUT_SHAPE
    num_classes = num_classes or config.NUM_CLASSES
    dropout_rate = dropout_rate if dropout_rate is not None else config.DROPOUT_RATE
    l2_reg = l2_reg if l2_reg is not None else config.L2_REGULARIZATION
    
    print(f"\n🏗️  Building {architecture.upper()} model...")
    print(f"   Input shape: {input_shape}")
    print(f"   Classes: {num_classes}")
    print(f"   Freeze base: {freeze_base}")
    
    if architecture == 'efficientnet':
        model = build_efficientnet(input_shape, num_classes, freeze_base, dropout_rate, l2_reg)
    elif architecture == 'resnet50':
        model = build_resnet50(input_shape, num_classes, freeze_base, dropout_rate, l2_reg)
    elif architecture == 'mobilenet':
        model = build_mobilenet(input_shape, num_classes, freeze_base, dropout_rate, l2_reg)
    elif architecture == 'inception':
        model = build_inception(input_shape, num_classes, freeze_base, dropout_rate, l2_reg)
    elif architecture == 'custom_cnn':
        model = build_custom_cnn(input_shape, num_classes, dropout_rate, l2_reg)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    
    print(f"\n✅ Model created: {model.count_params():,} total parameters")
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"   Trainable parameters: {trainable_params:,}")
    
    return model


def build_efficientnet(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    freeze_base: bool,
    dropout_rate: float,
    l2_reg: float
) -> Model:
    """Build EfficientNet-based model"""
    
    # Use EfficientNetB3 for good balance of accuracy and efficiency
    base_model = EfficientNetB3(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling=None
    )
    
    # Freeze base layers if specified
    base_model.trainable = not freeze_base
    
    # Build custom head
    inputs = keras.Input(shape=input_shape)
    
    # Data augmentation layers (applied during training only)
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(0.2)(x)
    x = layers.RandomZoom(0.2)(x)
    x = layers.RandomContrast(0.2)(x)
    
    # Base model
    x = base_model(x, training=False)
    
    # Global pooling with attention
    x = layers.GlobalAveragePooling2D(name='global_avg_pool')(x)
    
    # Squeeze-and-Excitation block
    x = squeeze_excite_block(x, ratio=16)
    
    # Dense layers with dropout
    x = layers.Dense(
        512, 
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_1'
    )(x)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Dropout(dropout_rate, name='dropout_1')(x)
    
    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='dense_2'
    )(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Dropout(dropout_rate * 0.5, name='dropout_2')(x)
    
    # Output layer with softmax for percentage predictions
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        kernel_regularizer=regularizers.l2(l2_reg),
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name='soil_classifier_efficientnet')
    
    return model


def build_resnet50(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    freeze_base: bool,
    dropout_rate: float,
    l2_reg: float
) -> Model:
    """Build ResNet50-based model"""
    
    base_model = ResNet50(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'
    )
    
    base_model.trainable = not freeze_base
    
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    
    x = layers.Dense(
        512,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name='soil_classifier_resnet50')
    
    return model


def build_mobilenet(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    freeze_base: bool,
    dropout_rate: float,
    l2_reg: float
) -> Model:
    """Build MobileNetV2-based model (lightweight for deployment)"""
    
    base_model = MobileNetV2(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'
    )
    
    base_model.trainable = not freeze_base
    
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    
    x = layers.Dense(
        256,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name='soil_classifier_mobilenet')
    
    return model


def build_inception(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    freeze_base: bool,
    dropout_rate: float,
    l2_reg: float
) -> Model:
    """Build Inception-based model"""
    
    base_model = InceptionV3(
        include_top=False,
        weights='imagenet',
        input_shape=input_shape,
        pooling='avg'
    )
    
    base_model.trainable = not freeze_base
    
    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    
    x = layers.Dense(
        512,
        activation='relu',
        kernel_regularizer=regularizers.l2(l2_reg)
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        name='predictions'
    )(x)
    
    model = Model(inputs, outputs, name='soil_classifier_inception')
    
    return model


def build_custom_cnn(
    input_shape: Tuple[int, int, int],
    num_classes: int,
    dropout_rate: float,
    l2_reg: float
) -> Model:
    """Build custom CNN from scratch (for comparison/baseline)"""
    
    inputs = keras.Input(shape=input_shape)
    
    # Block 1
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SpatialDropout2D(0.1)(x)
    
    # Block 2
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SpatialDropout2D(0.15)(x)
    
    # Block 3
    x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SpatialDropout2D(0.2)(x)
    
    # Block 4
    x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.SpatialDropout2D(0.25)(x)
    
    # Block 5
    x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(512, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Dense layers
    x = layers.Dense(512, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)
    
    x = layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(l2_reg))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate * 0.5)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)
    
    model = Model(inputs, outputs, name='soil_classifier_custom_cnn')
    
    return model


def squeeze_excite_block(x, ratio=16):
    """Squeeze-and-Excitation block for channel attention"""
    
    filters = x.shape[-1]
    se = layers.GlobalAveragePooling2D()(x) if len(x.shape) == 4 else x
    se = layers.Dense(filters // ratio, activation='relu')(se)
    se = layers.Dense(filters, activation='sigmoid')(se)
    
    if len(x.shape) == 4:
        se = layers.Reshape((1, 1, filters))(se)
        x = layers.Multiply()([x, se])
    else:
        x = layers.Multiply()([x, se])
    
    return x


def unfreeze_model(model: Model, num_layers: int = None) -> Model:
    """
    Unfreeze layers for fine-tuning
    
    Args:
        model: The model to unfreeze
        num_layers: Number of layers to unfreeze from the end (None = all)
    
    Returns:
        Model with unfrozen layers
    """
    
    # Find the base model
    for layer in model.layers:
        if isinstance(layer, Model):
            base_model = layer
            break
    else:
        print("⚠️  No base model found, unfreezing all layers")
        model.trainable = True
        return model
    
    # Unfreeze layers
    base_model.trainable = True
    
    if num_layers is not None:
        # Freeze all except last num_layers
        for layer in base_model.layers[:-num_layers]:
            layer.trainable = False
        
        trainable_count = sum([1 for l in base_model.layers if l.trainable])
        print(f"🔓 Unfroze {trainable_count} layers for fine-tuning")
    else:
        print(f"🔓 Unfroze all {len(base_model.layers)} layers for fine-tuning")
    
    return model


def compile_model(
    model: Model,
    learning_rate: float = None,
    optimizer: str = None,
    fine_tuning: bool = False
) -> Model:
    """
    Compile the model with optimizer and loss function
    
    Args:
        model: The model to compile
        learning_rate: Learning rate for optimizer
        optimizer: Optimizer type ('adam', 'adamw', 'sgd')
        fine_tuning: Whether this is for fine-tuning phase
    
    Returns:
        Compiled model
    """
    
    if fine_tuning:
        learning_rate = learning_rate or config.FINE_TUNING_LEARNING_RATE
    else:
        learning_rate = learning_rate or config.INITIAL_LEARNING_RATE
    
    optimizer = optimizer or config.OPTIMIZER
    
    # Create optimizer
    if optimizer == 'adam':
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer == 'adamw':
        opt = keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=config.WEIGHT_DECAY
        )
    elif optimizer == 'sgd':
        opt = keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True
        )
    else:
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    
    # Compile with categorical crossentropy and metrics
    model.compile(
        optimizer=opt,
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc', multi_label=True),
            keras.metrics.TopKCategoricalAccuracy(k=2, name='top2_accuracy')
        ]
    )
    
    phase = "fine-tuning" if fine_tuning else "initial training"
    print(f"\n✅ Model compiled for {phase}")
    print(f"   Optimizer: {optimizer}")
    print(f"   Learning rate: {learning_rate}")
    
    return model


def get_learning_rate_scheduler(
    initial_lr: float,
    decay_type: str = 'cosine',
    warmup_epochs: int = 5,
    total_epochs: int = 50
):
    """Create learning rate scheduler"""
    
    if decay_type == 'cosine':
        # Cosine decay with warmup
        def lr_schedule(epoch):
            if epoch < warmup_epochs:
                return initial_lr * (epoch + 1) / warmup_epochs
            else:
                progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
                return initial_lr * 0.5 * (1 + tf.math.cos(tf.constant(3.14159) * progress))
        
        return keras.callbacks.LearningRateScheduler(lr_schedule)
    
    elif decay_type == 'step':
        # Step decay
        def lr_schedule(epoch):
            if epoch < 10:
                return initial_lr
            elif epoch < 20:
                return initial_lr * 0.1
            elif epoch < 30:
                return initial_lr * 0.01
            else:
                return initial_lr * 0.001
        
        return keras.callbacks.LearningRateScheduler(lr_schedule)
    
    elif decay_type == 'exponential':
        # Exponential decay
        return keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    
    else:
        raise ValueError(f"Unknown decay type: {decay_type}")


def print_model_summary(model: Model):
    """Print detailed model summary"""
    
    print("\n" + "=" * 60)
    print("📋 MODEL SUMMARY")
    print("=" * 60)
    
    model.summary()
    
    print("\n" + "-" * 60)
    print("Layer Details:")
    print("-" * 60)
    
    trainable_count = 0
    non_trainable_count = 0
    
    for layer in model.layers:
        trainable = layer.trainable
        params = layer.count_params()
        
        if trainable:
            trainable_count += params
        else:
            non_trainable_count += params
        
        status = "🟢" if trainable else "🔴"
        print(f"{status} {layer.name}: {params:,} params")
    
    print("\n" + "-" * 60)
    print(f"Total trainable params: {trainable_count:,}")
    print(f"Total non-trainable params: {non_trainable_count:,}")
    print(f"Total params: {trainable_count + non_trainable_count:,}")
    print("=" * 60)


if __name__ == "__main__":
    # Test model creation
    print("=" * 60)
    print("🌾 Zenith Farms - Model Architecture Test")
    print("=" * 60)
    
    # Create and compile model
    model = create_model(
        architecture='efficientnet',
        freeze_base=True
    )
    
    model = compile_model(model, fine_tuning=False)
    
    print_model_summary(model)
    
    # Test inference
    import numpy as np
    dummy_input = np.random.randn(1, *config.INPUT_SHAPE).astype(np.float32)
    output = model.predict(dummy_input, verbose=0)
    
    print(f"\n🧪 Test inference:")
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Predictions: {output[0]}")
    print(f"   Sum: {output.sum():.4f} (should be ~1.0)")





