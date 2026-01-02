# model.py

import tensorflow as tf
import numpy as np
from tensorflow.keras import layers, models, optimizers, regularizers
from config import Config

# =========================
# ATTENTION LAYER
# =========================
class AttentionLayer(layers.Layer):
    """Self-attention mechanism for temporal data"""
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
    
    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True
        )
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True
        )
        super(AttentionLayer, self).build(input_shape)
    
    def call(self, x):
        # e = tanh(x * W + b)
        e = tf.nn.tanh(tf.matmul(x, self.W) + self.b)
        # a = softmax(e) (Attention weights)
        a = tf.nn.softmax(e, axis=1)
        # output = x * a (Context vector before sum)
        output = x * a
        # return context_vector (summed), attention_weights
        return tf.reduce_sum(output, axis=1), a
    
    
    def get_config(self):
        return super(AttentionLayer, self).get_config()

# =========================
# FOCAL LOSS
# =========================
class CategoricalFocalLoss(tf.keras.losses.Loss):
    """
    Focal Loss for multiclass classification.
    FL(p_t) = -alpha * (1 - p_t)**gamma * log(p_t)
    """
    def __init__(self, gamma=2.5, alpha=[0.25, 0.25, 0.25, 0.25, 0.25], num_classes=Config.NUM_CLASSES, **kwargs):
        super(CategoricalFocalLoss, self).__init__(**kwargs)
        self.gamma = gamma
        self.alpha = np.array(alpha, dtype=np.float32) if isinstance(alpha, (list, tuple)) else alpha
        self.num_classes = num_classes

    def call(self, y_true, y_pred):
        # y_true: Sparse (integers) or One-hot? We use sparse_categorical_crossentropy usually.
        # But for custom loss, it's safer to handle both. Here assuming sparse input from training loop.
        
        # Convert sparse to one-hot if needed
        if len(y_true.shape) == 1 or (len(y_true.shape) == 2 and y_true.shape[1] == 1):
             y_true = tf.one_hot(tf.cast(y_true, tf.int32), depth=self.num_classes)
             
        # y_pred are LOGITS now, so we apply softmax for the loss calculation internally/manually
        # OR we use from_logits=True if using standard loss.
        # Here we manually apply softmax for probability calculation
        y_pred = tf.nn.softmax(y_pred)

        # Clip probabilities to avoid log(0)
        epsilon = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        # Cross entropy part
        cross_entropy = -y_true * tf.math.log(y_pred)
        
        # Focal part
        weight = self.alpha * y_true * tf.math.pow((1 - y_pred), self.gamma)
        
        loss = weight * cross_entropy
        return tf.reduce_sum(loss, axis=1)

    def get_config(self):
        config = super().get_config()
        config.update({'gamma': self.gamma, 'alpha': self.alpha})
        return config

# =========================
# MODEL BUILDER
# =========================
class ModelBuilder:
    @staticmethod
    def create_model(input_shape, num_classes=Config.NUM_CLASSES):
        """Build CNN-BiLSTM-Attention model"""
        inputs = layers.Input(shape=input_shape, name='ecg_input')
        
        # CNN Feature Extraction
        x = layers.Conv1D(32, 7, padding="same", activation="relu", kernel_regularizer=regularizers.l2(0.001), name='conv1')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv1D(64, 5, padding="same", activation="relu", kernel_regularizer=regularizers.l2(0.001), name='conv2')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.4)(x)
        
        x = layers.Conv1D(128, 3, padding="same", activation="relu", kernel_regularizer=regularizers.l2(0.001), name='conv3')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Dropout(0.5)(x)
        
        # BiLSTM Temporal Processing
        x = layers.Bidirectional(
            layers.LSTM(64, return_sequences=True, name='lstm1')
        )(x)
        x = layers.Dropout(0.5)(x)
        
        # Layer Normalization before Attention (Stabilize Gradients)
        x = layers.LayerNormalization(name='layer_norm')(x)

        # Attention Mechanism
        # Returns: context_vector (Pooled), attention_weights
        context_vector, attention_weights = AttentionLayer(name='attention')(x)
        
        # == INPUT 2: RR INTERVAL FEATURES ==
        inputs_features = layers.Input(shape=(4,), name='rr_features') # RR_prev, RR_next, RR_avg, RR_ratio
        xf = layers.Dense(16, activation="relu", name='feat_dense1')(inputs_features)
        
        # == CONCATENATION ==
        # Combine Context with RR Features
        combined = layers.Concatenate(name='concat')([context_vector, xf])
        
        # Dense Classification
        x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001), name='dense1')(combined)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001), name='dense2')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output Logits
        outputs = layers.Dense(num_classes, activation=None, kernel_regularizer=regularizers.l2(0.001), name='output')(x)
        
        # Define the model with two outputs: [Classification, Attention Weights]
        # and TWO Inputs
        model = models.Model(inputs=[inputs, inputs_features], outputs=[outputs, attention_weights])
        
        # Compile with advanced optimizer
        optimizer = optimizers.Adam(
            learning_rate=Config.LEARNING_RATE,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-07
        )
        
        # CRITICAL FIX: The loss and metrics must be lists of length 2
        # to match the model's two outputs ([outputs, attention_weights]).
        model.compile(
            optimizer=optimizer,
            loss=[
                CategoricalFocalLoss(gamma=2.5, alpha=[0.1, 0.3, 0.5, 0.5, 0.3]),  # Output 1: Focal Loss (Logits input handled by loss)
                None                                # Output 2: Attention (No Loss needed for attention weights)
            ],
            metrics=[
                'accuracy',                         # Output 1: Classification Metric
                None                                # Output 2: Attention (No Metric needed)
            ],
            run_eagerly=True                        # Fix for implicit numpy conversions in Keras 3/TF 2.x
        )

        return model
