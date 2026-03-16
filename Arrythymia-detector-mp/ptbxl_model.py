# ptbxl_model.py

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers, optimizers

from ptbxl_config import PTBXLConfig

class AttentionLayer(layers.Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        dim = input_shape[-1]
        self.W = self.add_weight(shape=(dim, dim), initializer="glorot_uniform", name="att_W", trainable=True)
        self.b = self.add_weight(shape=(dim,), initializer="zeros", name="att_b", trainable=True)
        self.u = self.add_weight(shape=(dim, 1), initializer="glorot_uniform", name="att_u", trainable=True)
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        # x shape: (batch_size, time_steps, features)
        u_it = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        score = tf.tensordot(u_it, self.u, axes=1)  # (batch_size, time_steps, 1)
        score = tf.squeeze(score, -1)              # (batch_size, time_steps)
        attention_weights = tf.nn.softmax(score, axis=1) # (batch_size, time_steps)
        
        # Multiply attention weights with inputs
        # attention_weights is (batch_size, time_steps) -> expand to (batch_size, time_steps, 1)
        context_vector = x * tf.expand_dims(attention_weights, -1)
        # Sum over time dimension
        context_vector = tf.reduce_sum(context_vector, axis=1) # (batch_size, features)
        
        return context_vector, attention_weights

    def compute_output_shape(self, input_shape):
        return [(input_shape[0], input_shape[-1]), (input_shape[0], input_shape[1])]

class PTBXLModelBuilder:
    @staticmethod
    def create_model(input_shape=(PTBXLConfig.INPUT_LENGTH, PTBXLConfig.NUM_LEADS), num_classes=PTBXLConfig.NUM_CLASSES):
        """Build 12-lead CNN-BiLSTM-Attention for Multi-Label Classification"""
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
        inputs_features = layers.Input(shape=(4,), name='rr_features') # Dummy RR for architect compatibility
        xf = layers.Dense(16, activation="relu", name='feat_dense1')(inputs_features)
        
        # == CONCATENATION ==
        combined = layers.Concatenate(name='concat')([context_vector, xf])
        
        # Dense Classification
        x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001), name='dense1')(combined)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001), name='dense2')(x)
        x = layers.Dropout(0.5)(x)
        
        # Output uses Sigmoid for Multi-label
        outputs = layers.Dense(num_classes, activation="sigmoid", kernel_regularizer=regularizers.l2(0.001), name='output')(x)
        
        model = models.Model(inputs=[inputs, inputs_features], outputs=[outputs, attention_weights])
        
        optimizer = optimizers.Adam(learning_rate=PTBXLConfig.LEARNING_RATE)
        
        # Compile Model targeting Multi-Label output
        model.compile(
            optimizer=optimizer,
            loss=[
                tf.keras.losses.BinaryCrossentropy(),  # Output 1: Multi-label Log Loss
                None                                   # Output 2: No loss for attention weights
            ],
            metrics=[
                [tf.keras.metrics.BinaryAccuracy(name='accuracy'), tf.keras.metrics.AUC(multi_label=True, name='auc')], 
                None
            ]
        )

        return model
