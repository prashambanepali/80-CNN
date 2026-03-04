import tensorflow as tf

def _conv_block(x, filters, k=3, s=1, name=None):
    x = tf.keras.layers.Conv2D(filters, k, strides=s, padding="same", use_bias=False,
                               name=None if name is None else f"{name}_conv")(x)
    x = tf.keras.layers.BatchNormalization(name=None if name is None else f"{name}_bn")(x)
    x = tf.keras.layers.ReLU(name=None if name is None else f"{name}_relu")(x)
    return x

def _branch(input_tensor, base_filters=32, name="branch"):
    x = _conv_block(input_tensor, base_filters,   3, 1, name=f"{name}_b1")
    x = _conv_block(x,            base_filters,   3, 1, name=f"{name}_b2")
    x = tf.keras.layers.MaxPool2D(2, name=f"{name}_p1")(x)

    x = _conv_block(x, base_filters*2, 3, 1, name=f"{name}_b3")
    x = _conv_block(x, base_filters*2, 3, 1, name=f"{name}_b4")
    x = tf.keras.layers.MaxPool2D(2, name=f"{name}_p2")(x)

    x = _conv_block(x, base_filters*4, 3, 1, name=f"{name}_b5")
    x = _conv_block(x, base_filters*4, 3, 1, name=f"{name}_b6")
    x = tf.keras.layers.MaxPool2D(2, name=f"{name}_p3")(x)

    x = _conv_block(x, base_filters*6, 3, 1, name=f"{name}_b7")
    x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    return x

def build_two_branch_cnn(img_size=224, num_classes=5, dropout=0.35, base_filters=32):
    ela_in = tf.keras.Input(shape=(img_size, img_size, 3), name="ela_in")
    srm_in = tf.keras.Input(shape=(img_size, img_size, 1), name="srm_in")

    ela_feat = _branch(ela_in, base_filters=base_filters, name="ela")
    srm_feat = _branch(srm_in, base_filters=base_filters, name="srm")

    x = tf.keras.layers.Concatenate(name="fusion_concat")([ela_feat, srm_feat])
    x = tf.keras.layers.Dense(256, activation="relu", name="fc1")(x)
    x = tf.keras.layers.Dropout(dropout, name="drop1")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="fc2")(x)
    x = tf.keras.layers.Dropout(dropout, name="drop2")(x)

    out = tf.keras.layers.Dense(num_classes, activation="softmax", name="pred")(x)
    return tf.keras.Model(inputs=[ela_in, srm_in], outputs=out, name="ELA_SRM_CustomCNN")
