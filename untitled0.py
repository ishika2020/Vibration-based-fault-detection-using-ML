import os
import numpy as np
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ReduceLROnPlateau

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, GlobalAveragePooling1D, Dense, Dropout, BatchNormalization, Activation, Add
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dropout, BatchNormalization, Activation
from tensorflow.keras.regularizers import l2


import tsaug
from tsaug import TimeWarp, AddNoise

# Constants
DATA_DIR = "/content/drive/MyDrive/fault_detection/CWRU-dataset-main" # Base directory for the dataset
DRIVE_END_SUBDIR = "12k_Drive_End_Bearing_Fault_Data"
NORMAL_SUBDIR = "Normal"
SIGNAL_KEY = 'X' # The CWRU file structure uses a variable name that starts with 'X' followed by a number, e.g., 'X105_DE_time'

def load_cwru_mat(file_path):
    """Loads a CWRU .mat file and extracts the vibration signal."""
    try:
        mat_data = loadmat(file_path)


        signal_key = [k for k in mat_data.keys() if 'DE_time' in k or 'FE_time' in k]

        if signal_key:
            signal = mat_data[signal_key[0]].flatten()
            return signal
        else:
            print(f"Warning: Could not find time-series data in {file_path}")
            return None
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None



def create_label_and_load(file_path):


    rel_path = os.path.relpath(file_path, DATA_DIR)
    parts = rel_path.split(os.sep)

    
    filename = os.path.basename(file_path)
    try:
        load_index = int(filename.split('_')[-1].split('.')[0])
    except:
        load_index = -1 

    
    if parts[0] == NORMAL_SUBDIR:
        label = "Normal"
    else:
        fault_type = parts[1]
        fault_size = parts[2]
        if fault_type == 'OR' and len(parts) >= 4 and parts[3].startswith('@'):
            label = f"{fault_type}_{fault_size}_{parts[3].replace('/', '').replace('\\', '')}"
        else:
            label = f"{fault_type}_{fault_size}"

    return label, load_index


data_list = []
labels_list = []
loads_list = [] 

for root, _, files in os.walk(DATA_DIR):
    for file in files:
        if file.endswith('.mat'):
            file_path = os.path.join(root, file)
            signal = load_cwru_mat(file_path)

            if signal is not None:
                label, load = create_label_and_load(file_path) 
                data_list.append(signal)
                labels_list.append(label)
                loads_list.append(load) 

data_list = []
labels_list = []


normal_path = os.path.join(DATA_DIR, NORMAL_SUBDIR)
fault_path = os.path.join(DATA_DIR, DRIVE_END_SUBDIR)


all_dirs = [normal_path] + [os.path.join(fault_path, d) for d in os.listdir(fault_path) if os.path.isdir(os.path.join(fault_path, d))]


for root, _, files in os.walk(DATA_DIR):
    for file in files:
        if file.endswith('.mat'):
            file_path = os.path.join(root, file)
            signal = load_cwru_mat(file_path)

            if signal is not None:
                
                label, load = create_label_and_load(file_path)
                data_list.append(signal)
                labels_list.append(label)

print(f"Total files processed: {len(data_list)}")
print(f"Unique labels found: {np.unique(labels_list)}")

import numpy as np

def add_gaussian_noise(signal, snr_db=20):

   
    signal_power = np.mean(signal**2)

    
    snr_linear = 10**(snr_db / 10)

    
    noise_power = signal_power / snr_linear

    
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)

    return signal + noise

def scaling(signal, scale_range=(0.8, 1.2)):

    
    scale_factor = np.random.uniform(low=scale_range[0], high=scale_range[1])

    return signal * scale_factor


SEGMENT_LENGTH = 2048
STEP_SIZE = int(SEGMENT_LENGTH * 0.5) 

X_segments = []
y_labels_int = []
y_loads = [] 


unique_labels = np.unique(labels_list)
label_to_int = {label: i for i, label in enumerate(unique_labels)}
n_classes = len(unique_labels)

for signal, label_str, load_int in zip(data_list, labels_list, loads_list):
    label_int = label_to_int[label_str]

    for i in range(0, len(signal) - SEGMENT_LENGTH, STEP_SIZE):
        segment = signal[i:i + SEGMENT_LENGTH]

        if len(segment) == SEGMENT_LENGTH:
            X_segments.append(segment)
            y_labels_int.append(label_int)
            y_loads.append(load_int) 

X_segments = np.array(X_segments)
y_labels_int = np.array(y_labels_int)
y_loads = np.array(y_loads) 




LOAD_TRAIN_PRIMARY = [1, 2] 
LOAD_TEST_TARGET = 3      
LOAD_MIX_PERCENT = 0.10   


train_indices_primary = np.where(np.isin(y_loads, LOAD_TRAIN_PRIMARY))[0]


target_indices = np.where(y_loads == LOAD_TEST_TARGET)[0]


from sklearn.model_selection import train_test_split as tts


mix_indices, test_indices = tts(
    target_indices,
    test_size=(1.0 - LOAD_MIX_PERCENT),
    random_state=42,
    stratify=y_labels_int[target_indices] 
)


train_indices = np.concatenate([train_indices_primary, mix_indices])


X_train_raw = X_segments[train_indices]
y_train_int_raw = y_labels_int[train_indices]

X_test_raw = X_segments[test_indices]
y_test_int_raw = y_labels_int[test_indices]

print(f"Split completed: Training on Loads {LOAD_TRAIN_PRIMARY} + {LOAD_MIX_PERCENT*100}% of Load {LOAD_TEST_TARGET}")
print(f"Testing on the remaining {1.0 - LOAD_MIX_PERCENT*100}% of Load {LOAD_TEST_TARGET}")
print(f"X_train_raw shape: {X_train_raw.shape}")
print(f"X_test_raw shape: {X_test_raw.shape}")





AUGMENTATION_FACTOR = 3
original_train_size = X_train_raw.shape[0]
print(f"Starting with {original_train_size} training samples. Augmenting by factor {AUGMENTATION_FACTOR}.")


time_warper = (TimeWarp() @ 0.5) 



X_train_augmented = [X_train_raw]
y_train_augmented_int = [y_train_int_raw] 

for i in range(AUGMENTATION_FACTOR):
    X_copy = X_train_raw.copy()

    
    X_warped = time_warper.augment(X_copy)

   
    for j in range(X_warped.shape[0]):
        if np.random.rand() < 0.5:
            scale_factor = np.random.uniform(low=0.9, high=1.1)
            X_warped[j, :] = X_warped[j, :] * scale_factor

    X_train_augmented.append(X_warped)
    y_train_augmented_int.append(y_train_int_raw) 


X_train_aug = np.concatenate(X_train_augmented, axis=0)
y_train_aug_int = np.concatenate(y_train_augmented_int, axis=0)

print(f"Augmentation finished. New training size: {X_train_aug.shape[0]}")


X_train = X_train_aug
y_train_int = y_train_aug_int


X_test = X_test_raw
y_test_int = y_test_int_raw


scaler = StandardScaler()


scaler.fit(X_train.flatten().reshape(-1, 1))

original_train_shape = X_train.shape
X_train = scaler.transform(X_train.flatten().reshape(-1, 1)).reshape(original_train_shape)


original_test_shape = X_test.shape
X_test = scaler.transform(X_test.flatten().reshape(-1, 1)).reshape(original_test_shape)

X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]
y_train_one_hot = to_categorical(y_train_int, num_classes=n_classes)
y_test_one_hot = to_categorical(y_test_int, num_classes=n_classes)

print("\nData normalized and shaped for Keras CNN.")
print(f"Final X_train shape: {X_train.shape}")
print(f"Final X_test shape: {X_test.shape}")

scaler = StandardScaler()
X_segments_normalized = scaler.fit_transform(X_segments.T).T 

print("Data standardized successfully.")


y_train_one_hot = to_categorical(y_train_int, num_classes=n_classes)
y_test_one_hot = to_categorical(y_test_int, num_classes=n_classes)


X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

print("-" * 50)
print("Final Data Shapes for Keras Model:")
print(f"X_train shape: {X_train.shape}")
print(f"y_train_one_hot shape: {y_train_one_hot.shape}")
print(f"X_test shape: {X_test.shape}")
print(f"y_test_one_hot shape: {y_test_one_hot.shape}")
print("-" * 50)

def build_lightweight_cnn(input_shape, num_classes):
    input_layer = Input(shape=input_shape)

    
    x = Conv1D(filters=16, kernel_size=64, strides=8, padding='same', name='conv1')(input_layer)
    x = BatchNormalization(name='bn1')(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=4, strides=4, name='pool1')(x) # Downsample significantly

    x = Conv1D(filters=32, kernel_size=16, strides=2, padding='same', name='conv2')(x)
    x = BatchNormalization(name='bn2')(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=2, strides=2, name='pool2')(x)


    x = Conv1D(filters=64, kernel_size=8, strides=1, padding='same', name='conv3')(x)
    x = BatchNormalization(name='bn3')(x)
    x = Activation('relu')(x)


    x = GlobalAveragePooling1D(name='global_avg_pool')(x)
    x = Dropout(0.6)(x)
    output_layer = Dense(num_classes, activation='softmax', name='output')(x)

    model = Model(inputs=input_layer, outputs=output_layer, name='Lightweight_CNN_Baseline')


    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    return model

def se_block(input_tensor, ratio=8):
    channels = K.int_shape(input_tensor)[-1]
    se = GlobalAveragePooling1D()(input_tensor)

   
    se = Dense(channels // ratio, activation='relu', use_bias=False)(se)
   
    se = Dense(channels, activation='sigmoid', use_bias=False)(se)

    se = tf.keras.layers.Reshape((1, channels))(se)

    
    output = tf.keras.layers.Multiply()([input_tensor, se])
    return output

def mscta_lite_block(input_tensor, filters):
    l2_reg = tf.keras.regularizers.l2(L2_REG)
    input_channels = K.int_shape(input_tensor)[-1]

   
    x = Conv1D(filters, kernel_size=16, strides=1, padding='same',
               kernel_regularizer=l2_reg)(input_tensor)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)

    attended_features = se_block(x)

    if input_channels != filters:
        residual = Conv1D(filters, kernel_size=1, strides=1,
                          padding='same', kernel_regularizer=l2_reg)(input_tensor)
    else:
        residual = input_tensor

    output = tf.keras.layers.Add()([attended_features, residual])
    return output

L2_REG = 1e-4

def build_mscta_lite_net(input_shape, num_classes):
    input_layer = Input(shape=input_shape)
    l2_reg = tf.keras.regularizers.l2(L2_REG)

    x = Conv1D(filters=8, kernel_size=32, strides=4, padding='same', kernel_regularizer=l2_reg)(input_layer)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv1D(filters=16, kernel_size=16, strides=2, padding='same', kernel_regularizer=l2_reg)(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=2, strides=2)(x)

    
    x = mscta_lite_block(x, filters=16)
    x = MaxPooling1D(pool_size=2, strides=2)(x)

   
    x = mscta_lite_block(x, filters=64)
    x = MaxPooling1D(pool_size=2, strides=2)(x)

    x = mscta_lite_block(x, filters=64)

  
    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.6)(x)
    output_layer = Dense(num_classes, activation='softmax', kernel_regularizer=l2_reg)(x)

    model = Model(inputs=input_layer, outputs=output_layer, name='M1_Core_Robust')

    model.compile(optimizer=Adam(learning_rate=1e-4),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

input_shape = (SEGMENT_LENGTH, 1) 
mscta_net = build_mscta_lite_net(input_shape, n_classes)
print("MSCTA-Net Model Summary:")
mscta_net.summary()


EPOCHS = 80
BATCH_SIZE = 64
VERBOSE = 1
INPUT_SHAPE = (SEGMENT_LENGTH, 1)

from tensorflow.keras.optimizers import Adam



def train_ensemble_member(model, model_name):
    print(f"\n--- Training {model_name} ---")

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(f'{model_name}_best_weights.h5', monitor='val_accuracy', save_best_only=True)
        
    ]

    model.compile(optimizer=Adam(learning_rate=1e-4), 
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    history = model.fit(
        X_train, y_train_one_hot,
        epochs=80, 
        batch_size=64,
        validation_split=0.15,
        callbacks=callbacks,
        verbose=1
    )

    model.load_weights(f'{model_name}_best_weights.h5')
    return model, history



# --- 1.(MSCTA-Net-Wide) ---
def build_mscta_lite_net_wide(input_shape, num_classes):
    
    input_layer = Input(shape=input_shape)
    l2_reg = tf.keras.regularizers.l2(L2_REG)

    x = Conv1D(filters=8, kernel_size=64, strides=8, padding='same', kernel_regularizer=l2_reg)(input_layer) 
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=4, strides=4)(x)

    x = mscta_lite_block(x, filters=16) 
    x = MaxPooling1D(pool_size=2, strides=2)(x)

    x = mscta_lite_block(x, filters=32) 
    x = MaxPooling1D(pool_size=2, strides=2)(x)

    x = mscta_lite_block(x, filters=32)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.6)(x)
    output_layer = Dense(num_classes, activation='softmax', kernel_regularizer=l2_reg)(x)

    model = Model(inputs=input_layer, outputs=output_layer, name='M1_Core_MSCTA_lite_Net_Wide')
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    return model

# --- 2. (MSCTA-Net-Deep) ---
def build_mscta_lite_net_deep(input_shape, num_classes):
    input_layer = Input(shape=input_shape)
    l2_reg = tf.keras.regularizers.l2(L2_REG)

    x = Conv1D(filters=8, kernel_size=64, strides=8, padding='same', kernel_regularizer=l2_reg)(input_layer)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = MaxPooling1D(pool_size=4, strides=4)(x)

  
    x = mscta_lite_block(x, filters=16)
    x = MaxPooling1D(pool_size=2, strides=2)(x)

 
    x = mscta_lite_block(x, filters=32)
    x = MaxPooling1D(pool_size=2, strides=2)(x)

    
    x = mscta_lite_block(x, filters=32)
    x = MaxPooling1D(pool_size=2, strides=2)(x) # Extra pooling

 
    x = mscta_lite_block(x, filters=32)

    x = GlobalAveragePooling1D()(x)
    x = Dropout(0.6)(x)
    output_layer = Dense(num_classes, activation='softmax', kernel_regularizer=l2_reg)(x)

    model = Model(inputs=input_layer, outputs=output_layer, name='M3_Core_MSCTA_lite_Net_Deep')
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
    return model


ensemble_members = {}


member1 = build_mscta_lite_net(INPUT_SHAPE, n_classes)
ensemble_members['M1_Core'], _ = train_ensemble_member(member1, 'M1_Core')


member2 = build_mscta_lite_net_wide(INPUT_SHAPE, n_classes)
ensemble_members['M2_Wide'], _ = train_ensemble_member(member2, 'M2_Wide')

member3 = build_mscta_lite_net_deep(INPUT_SHAPE, n_classes)
ensemble_members['M3_Deep'], _ = train_ensemble_member(member3, 'M3_Deep')

print("\nAll ensemble members trained successfully.")

def ensemble_predict(ensemble_models, X_data):
    predictions = [model.predict(X_data, verbose=0) for model in ensemble_models.values()]

    avg_probabilities = np.mean(predictions, axis=0)

    final_prediction = np.argmax(avg_probabilities, axis=1)

    return final_prediction, avg_probabilities


y_pred_ensemble_int, y_prob_ensemble = ensemble_predict(ensemble_members, X_test)

print("\nEnsemble prediction complete.")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


y_test_true_int = np.argmax(y_test_one_hot, axis=1)

print("--- Individual Model Evaluation (Test Set) ---")
best_single_accuracy = 0
best_single_model_name = ""


for name, model in ensemble_members.items():
    y_pred_int = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test_true_int, y_pred_int)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_single_accuracy:
        best_single_accuracy = acc
        best_single_model_name = name

ensemble_acc = accuracy_score(y_test_true_int, y_pred_ensemble_int)
print("\n-------------------------------------------")
print(f"Best Single Model: {best_single_model_name} (Acc: {best_single_accuracy:.4f})")
print(f"MSCTA-EnsembleNet Accuracy: {ensemble_acc:.4f}")
print("-------------------------------------------")

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


y_test_true_int = np.argmax(y_test_one_hot, axis=1)

print("--- Individual Model Evaluation (Test Set) ---")
best_single_accuracy = 0
best_single_model_name = ""


for name, model in ensemble_members.items():
    y_pred_int = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test_true_int, y_pred_int)
    print(f"{name} Accuracy: {acc:.4f}")

    if acc > best_single_accuracy:
        best_single_accuracy = acc
        best_single_model_name = name

ensemble_acc = accuracy_score(y_test_true_int, y_pred_ensemble_int)
print("\n-------------------------------------------")
print(f"Best Single Model: {best_single_model_name} (Acc: {best_single_accuracy:.4f})")
print(f"MSCTA-EnsembleNet Accuracy: {ensemble_acc:.4f}")
print("-------------------------------------------")


print("\n--- MSCTA-EnsembleNet Classification Report ---")

test_labels_unique = np.unique(y_test_true_int)

int_to_label = {i: label for label, i in label_to_int.items()}

target_names_for_report = [int_to_label[i] for i in sorted(test_labels_unique)]


print(classification_report(y_test_true_int, y_pred_ensemble_int, labels=test_labels_unique, target_names=target_names_for_report))


cm = confusion_matrix(y_test_true_int, y_pred_ensemble_int, labels=test_labels_unique)
print("\n--- MSCTA-EnsembleNet Confusion Matrix ---")
print(cm)

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names_for_report, yticklabels=target_names_for_report)
plt.title('MSCTA-EnsembleNet Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()

from sklearn.manifold import TSNE

last_multiply_layer = None
for layer in reversed(member1.layers):
    if isinstance(layer, tf.keras.layers.Multiply):
        last_multiply_layer = layer
        break

if last_multiply_layer is None:
    raise ValueError("Could not find a Multiply layer in the model.")

feature_extractor = Model(inputs=member1.input,
                          outputs=last_multiply_layer.output)


n_samples = min(5000, len(X_test))
X_subset = X_test[:n_samples]
y_subset = y_test_true_int[:n_samples]

test_features = feature_extractor.predict(X_subset, verbose=0)


test_features_flat = test_features.reshape(test_features.shape[0], -1)


print("\nRunning t-SNE on extracted features (this may take a few minutes)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
tsne_results = tsne.fit_transform(test_features_flat)


plt.figure(figsize=(12, 10))
scatter = plt.scatter(tsne_results[:, 0], tsne_results[:, 1], c=y_subset,
                      cmap='Spectral', alpha=0.7)

legend1 = plt.legend(*scatter.legend_elements(),
                     loc="lower left", title="Classes",
                     labels=target_names_for_report) 

plt.gca().add_artist(legend1)
plt.title('t-SNE Visualization of Feature Space (MSCTA-Net)')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.grid(True, linestyle='--', alpha=0.6)
plt.show()

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score



print("\n--- FINAL MSCTA-EnsembleNet CLASSIFICATION REPORT (Unseen Load) ---")
print(classification_report(y_test_true_int, y_pred_ensemble_int, target_names=target_names_for_report, digits=4))


cm = confusion_matrix(y_test_true_int, y_pred_ensemble_int)


plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names_for_report, yticklabels=target_names_for_report)
plt.title(f'MSCTA-EnsembleNet Confusion Matrix (Accuracy: {accuracy_score(y_test_true_int, y_pred_ensemble_int):.4f})')
plt.xlabel('Predicted Fault Condition')
plt.ylabel('True Fault Condition')
plt.show()

import time
import os
import tensorflow as tf

print("\n--- MODEL COMPACTNESS AND EFFICIENCY REPORT ---")

total_params = 0
print("\n[1] TRAINABLE PARAMETERS:")
for name, model in ensemble_members.items():
    params = model.count_params()
    total_params += params
    print(f"  - {name}: {params:,} parameters")

print(f"  - TOTAL ENSEMBLE PARAMETERS (M1+M2+M3): {total_params:,} parameters")


N_SAMPLES = len(X_test)
N_ENSEMBLE = len(ensemble_members)

start_time = time.time()

predictions_list = [model.predict(X_test, verbose=0) for model in ensemble_members.values()]
end_time = time.time()

total_pred_time_sec = end_time - start_time
total_pred_time_ms = total_pred_time_sec * 1000


TOTAL_PREDICTIONS_COUNT = N_SAMPLES * N_ENSEMBLE

avg_latency_per_sample_ms = total_pred_time_ms / N_SAMPLES
avg_latency_per_ensemble_prediction_ms = total_pred_time_ms / TOTAL_PREDICTIONS_COUNT

print("\n[2] INFERENCE LATENCY:")
print(f"  - Total test samples: {N_SAMPLES:,}")
print(f"  - Total time for ALL ensemble predictions: {total_pred_time_ms:.2f} ms")
print(f"  - Average Latency per SINGLE MODEL prediction (compactness check): {avg_latency_per_ensemble_prediction_ms:.3f} ms")
print(f"  - Average Latency per FINAL ENSEMBLE prediction (deployment check): {avg_latency_per_sample_ms:.3f} ms")


print("\n--- FINAL MODEL SAVING ---")


for name, model in ensemble_members.items():
    model_path = f'{name}_Final.keras'
    model.save(model_path)
    file_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    print(f"  - Model saved: {model_path} (Size: {file_size_mb:.2f} MB)")

print("\nProject successfully concluded. Results are ready for final reporting.")

import tensorflow as tf


model_to_quantize = tf.keras.models.load_model('M1_Core_Final.keras')

converter = tf.lite.TFLiteConverter.from_keras_model(model_to_quantize)


converter.optimizations = [tf.lite.Optimize.DEFAULT]


tflite_quant_model = converter.convert()

with open('M1_Core_Final_INT8.tflite', 'wb') as f:
    f.write(tflite_quant_model)

print("M1_Core model successfully quantized to INT8 and saved.")


