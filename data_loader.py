"""
Zenith Farms - Soil Classification AI
Data Loading and Augmentation Pipeline
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, List, Dict
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import albumentations as A
from PIL import Image
import cv2
from tqdm import tqdm

import config


class AdvancedAugmentation:
    """Advanced augmentation pipeline using Albumentations"""
    
    def __init__(self, is_training: bool = True):
        self.is_training = is_training
        self.transform = self._build_transform()
    
    def _build_transform(self) -> A.Compose:
        """Build augmentation pipeline based on training/inference mode"""
        
        if self.is_training:
            return A.Compose([
                # Geometric transformations
                A.RandomRotate90(p=0.5),
                A.Flip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.2,
                    scale_limit=0.2,
                    rotate_limit=45,
                    border_mode=cv2.BORDER_REFLECT_101,
                    p=0.7
                ),
                A.OneOf([
                    A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.3),
                    A.GridDistortion(p=0.3),
                    A.OpticalDistortion(distort_limit=0.3, p=0.3),
                ], p=0.3),
                
                # Color transformations
                A.OneOf([
                    A.RandomBrightnessContrast(
                        brightness_limit=0.3,
                        contrast_limit=0.3,
                        p=0.5
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=20,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=0.5
                    ),
                    A.RGBShift(
                        r_shift_limit=25,
                        g_shift_limit=25,
                        b_shift_limit=25,
                        p=0.5
                    ),
                ], p=0.8),
                
                # CLAHE for soil texture enhancement
                A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.4),
                
                # Blur and noise
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7), p=0.3),
                    A.MotionBlur(blur_limit=7, p=0.3),
                    A.MedianBlur(blur_limit=7, p=0.3),
                ], p=0.3),
                
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
                
                # Random shadows (helpful for outdoor soil images)
                A.RandomShadow(
                    shadow_roi=(0, 0.5, 1, 1),
                    num_shadows_limit=(1, 3),
                    shadow_dimension=5,
                    p=0.3
                ),
                
                # Cutout/CoarseDropout for regularization
                A.CoarseDropout(
                    max_holes=8,
                    max_height=32,
                    max_width=32,
                    min_holes=1,
                    fill_value=0,
                    p=0.3
                ),
                
                # Final resize and normalization
                A.Resize(config.IMG_HEIGHT, config.IMG_WIDTH),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet means
                    std=[0.229, 0.224, 0.225],    # ImageNet stds
                ),
            ])
        else:
            # Inference: only resize and normalize
            return A.Compose([
                A.Resize(config.IMG_HEIGHT, config.IMG_WIDTH),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ])
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply augmentation to a single image"""
        augmented = self.transform(image=image)
        return augmented['image']


def load_image(image_path: str, target_size: Tuple[int, int] = None) -> np.ndarray:
    """Load and preprocess a single image"""
    try:
        img = Image.open(image_path).convert('RGB')
        img = np.array(img)
        
        if target_size:
            img = cv2.resize(img, target_size)
        
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None


def load_dataset(
    data_dir: Path,
    augmentation: Optional[AdvancedAugmentation] = None,
    shuffle: bool = True
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load all images from dataset directory
    
    Returns:
        images: numpy array of images
        labels: numpy array of one-hot encoded labels
        filenames: list of original filenames
    """
    images = []
    labels = []
    filenames = []
    
    print(f"\n📂 Loading dataset from: {data_dir}")
    
    for class_idx, class_name in enumerate(config.SOIL_CLASSES):
        class_dir = data_dir / class_name
        
        if not class_dir.exists():
            print(f"⚠️  Warning: Class directory not found: {class_dir}")
            continue
        
        # Get all image files
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            image_files.extend(list(class_dir.glob(ext)))
        
        print(f"   📁 {class_name}: {len(image_files)} images")
        
        for img_path in tqdm(image_files, desc=f"   Loading {class_name}", leave=False):
            img = load_image(str(img_path), (config.IMG_WIDTH, config.IMG_HEIGHT))
            
            if img is not None:
                if augmentation:
                    img = augmentation(img)
                
                images.append(img)
                labels.append(class_idx)
                filenames.append(str(img_path))
    
    images = np.array(images, dtype=np.float32)
    labels = np.array(labels)
    
    # One-hot encode labels
    labels_onehot = tf.keras.utils.to_categorical(labels, num_classes=config.NUM_CLASSES)
    
    if shuffle:
        indices = np.random.permutation(len(images))
        images = images[indices]
        labels_onehot = labels_onehot[indices]
        filenames = [filenames[i] for i in indices]
    
    print(f"\n✅ Dataset loaded: {len(images)} images, {config.NUM_CLASSES} classes")
    print(f"   Image shape: {images[0].shape}")
    
    return images, labels_onehot, filenames


def create_data_generators(
    train_dir: Path,
    validation_split: float = 0.2,
    batch_size: int = 32
) -> Tuple[tf.keras.utils.Sequence, tf.keras.utils.Sequence, Dict]:
    """
    Create training and validation data generators with augmentation
    
    Returns:
        train_generator: Training data generator
        val_generator: Validation data generator
        class_weights: Dictionary of class weights for imbalanced data
    """
    
    # Training augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=config.AUGMENTATION_CONFIG['rotation_range'],
        width_shift_range=config.AUGMENTATION_CONFIG['width_shift_range'],
        height_shift_range=config.AUGMENTATION_CONFIG['height_shift_range'],
        shear_range=config.AUGMENTATION_CONFIG['shear_range'],
        zoom_range=config.AUGMENTATION_CONFIG['zoom_range'],
        horizontal_flip=config.AUGMENTATION_CONFIG['horizontal_flip'],
        vertical_flip=config.AUGMENTATION_CONFIG['vertical_flip'],
        brightness_range=config.AUGMENTATION_CONFIG['brightness_range'],
        channel_shift_range=config.AUGMENTATION_CONFIG['channel_shift_range'],
        fill_mode='reflect',
        validation_split=validation_split,
        preprocessing_function=preprocess_for_model
    )
    
    # Validation: only rescaling
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split,
        preprocessing_function=preprocess_for_model
    )
    
    print(f"\n🔄 Creating data generators...")
    print(f"   Training directory: {train_dir}")
    print(f"   Validation split: {validation_split * 100}%")
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True,
        seed=config.RANDOM_SEED
    )
    
    val_generator = val_datagen.flow_from_directory(
        train_dir,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False,
        seed=config.RANDOM_SEED
    )
    
    # Compute class weights
    class_weights = None
    if config.USE_CLASS_WEIGHTS:
        class_weights = compute_class_weights(train_generator.classes)
    
    print(f"\n✅ Data generators created:")
    print(f"   Training samples: {train_generator.samples}")
    print(f"   Validation samples: {val_generator.samples}")
    print(f"   Classes: {train_generator.class_indices}")
    
    return train_generator, val_generator, class_weights


def compute_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """Compute class weights for imbalanced dataset"""
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    return dict(enumerate(class_weights))


def preprocess_for_model(image: np.ndarray) -> np.ndarray:
    """Preprocess image for the specific model architecture"""
    if config.MODEL_ARCHITECTURE == 'efficientnet':
        return tf.keras.applications.efficientnet.preprocess_input(image)
    elif config.MODEL_ARCHITECTURE == 'resnet50':
        return tf.keras.applications.resnet50.preprocess_input(image)
    elif config.MODEL_ARCHITECTURE == 'mobilenet':
        return tf.keras.applications.mobilenet_v2.preprocess_input(image)
    else:
        return image / 255.0


def create_tf_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 32,
    is_training: bool = True,
    augment: bool = True
) -> tf.data.Dataset:
    """Create optimized TensorFlow dataset with augmentation"""
    
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    
    if is_training and augment:
        # Apply augmentation
        dataset = dataset.map(
            lambda x, y: (tf_augment(x), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    
    if is_training:
        dataset = dataset.shuffle(buffer_size=1000)
    
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    
    return dataset


@tf.function
def tf_augment(image: tf.Tensor) -> tf.Tensor:
    """TensorFlow-native augmentation for performance"""
    
    # Random flip
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    
    # Random rotation (90 degree increments)
    k = tf.random.uniform([], 0, 4, dtype=tf.int32)
    image = tf.image.rot90(image, k)
    
    # Random brightness/contrast
    image = tf.image.random_brightness(image, max_delta=0.2)
    image = tf.image.random_contrast(image, lower=0.8, upper=1.2)
    image = tf.image.random_saturation(image, lower=0.8, upper=1.2)
    image = tf.image.random_hue(image, max_delta=0.1)
    
    # Ensure values are clipped
    image = tf.clip_by_value(image, 0.0, 1.0)
    
    return image


def get_test_generator(test_dir: Path, batch_size: int = 32):
    """Create test data generator"""
    
    test_datagen = ImageDataGenerator(
        rescale=1./255,
        preprocessing_function=preprocess_for_model
    )
    
    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=(config.IMG_HEIGHT, config.IMG_WIDTH),
        batch_size=batch_size,
        class_mode='categorical',
        shuffle=False
    )
    
    print(f"\n✅ Test generator created: {test_generator.samples} samples")
    
    return test_generator


def visualize_augmentations(image_path: str, num_augmentations: int = 9):
    """Visualize augmentation effects on a single image"""
    import matplotlib.pyplot as plt
    
    augmentation = AdvancedAugmentation(is_training=True)
    original = load_image(image_path)
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    axes = axes.flatten()
    
    for i in range(num_augmentations):
        augmented = augmentation(original.copy())
        
        # Denormalize for visualization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        augmented = (augmented * std + mean) * 255
        augmented = np.clip(augmented, 0, 255).astype(np.uint8)
        
        axes[i].imshow(augmented)
        axes[i].set_title(f'Augmentation {i+1}')
        axes[i].axis('off')
    
    plt.suptitle('Data Augmentation Examples', fontsize=14)
    plt.tight_layout()
    plt.savefig(config.RESULTS_DIR / 'augmentation_examples.png', dpi=150)
    plt.close()
    
    print(f"✅ Augmentation examples saved to {config.RESULTS_DIR / 'augmentation_examples.png'}")


def get_dataset_statistics(data_dir: Path) -> Dict:
    """Get dataset statistics"""
    stats = {
        'total_images': 0,
        'classes': {},
        'image_sizes': []
    }
    
    for class_name in config.SOIL_CLASSES:
        class_dir = data_dir / class_name
        if class_dir.exists():
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(list(class_dir.glob(ext)))
            
            stats['classes'][class_name] = len(image_files)
            stats['total_images'] += len(image_files)
            
            # Sample image sizes
            for img_path in image_files[:5]:
                try:
                    img = Image.open(img_path)
                    stats['image_sizes'].append(img.size)
                except:
                    pass
    
    return stats


if __name__ == "__main__":
    # Test data loading
    print("=" * 60)
    print("🌾 Zenith Farms - Data Loader Test")
    print("=" * 60)
    
    # Get dataset statistics
    print("\n📊 Training Dataset Statistics:")
    train_stats = get_dataset_statistics(config.TRAIN_DIR)
    for class_name, count in train_stats['classes'].items():
        print(f"   {class_name}: {count} images")
    print(f"   Total: {train_stats['total_images']} images")
    
    print("\n📊 Test Dataset Statistics:")
    test_stats = get_dataset_statistics(config.TEST_DIR)
    for class_name, count in test_stats['classes'].items():
        print(f"   {class_name}: {count} images")
    print(f"   Total: {test_stats['total_images']} images")
    
    # Create data generators
    train_gen, val_gen, class_weights = create_data_generators(
        config.TRAIN_DIR,
        validation_split=config.VALIDATION_SPLIT,
        batch_size=config.BATCH_SIZE
    )
    
    print(f"\n⚖️  Class Weights: {class_weights}")





