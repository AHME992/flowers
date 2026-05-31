import tensorflow as tf
from tensorflow.keras.metrics import Precision, Recall


class FlowerClassifier(tf.keras.Model):

    def __init__(self):
        super(FlowerClassifier, self).__init__()

        # Convolutional layers
        self.conv1 = tf.keras.layers.Conv2D(filters=32, kernel_size=(3, 3), activation='relu')
        self.conv2 = tf.keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu')

        # Max pooling layers
        self.max_pool1 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))
        self.max_pool2 = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))

        # Fully connected layer
        self.fc = tf.keras.layers.Dense(units=1024, activation='relu')

        # Output layer
        self.out = tf.keras.layers.Dense(units=5, activation='softmax')

    def call(self, inputs):
        # Forward pass definition
        x = self.conv1(inputs)
        x = self.max_pool1(x)
        x = self.conv2(x)
        x = self.max_pool2(x)
        x = tf.keras.layers.Flatten()(x)
        x = self.fc(x)
        return self.out(x)


if __name__ == "__main__":

    # path to training dataset
    dataset_path = r"C:\Users\munth\Downloads\dataset flowers\train"

    print("Loading data partitions from local storage...")

    # 1. Load 70% of the dataset for the training process
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.3,  # Reserves 30% for validation and testing pipelines combined
        subset="training",
        seed=123,
        image_size=(64, 64),
        batch_size=32,
        label_mode='categorical'
    )

    # Load 30% into a temporary storage dataset
    remaining_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_path,
        validation_split=0.3,
        subset="validation",
        seed=123,
        image_size=(64, 64),
        batch_size=32,
        label_mode='categorical'
    )

    # Partition the remaining dataset
    cardinality = tf.data.experimental.cardinality(remaining_ds).numpy()
    val_batches = cardinality // 2

    val_ds = remaining_ds.take(val_batches)
    test_ds = remaining_ds.skip(val_batches)

    print("Dataset configuration and partition splits completed successfully.")

    # Image Normalization
    normalization_layer = tf.keras.layers.Rescaling(1. / 255)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))
    test_ds = test_ds.map(lambda x, y: (normalization_layer(x), y))

    # Model instantiation
    model = FlowerClassifier()


    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', Precision(name='precision'), Recall(name='recall')]
    )

    # train the classifier network
    print("\n--- Starting Training Stage ---")
    model.fit(train_ds, validation_data=val_ds, epochs=10)

    #  performance metrics on isolated testing datasets
    print("\n--- Starting Final Evaluation on Testing Data ---")
    results = model.evaluate(test_ds)

    # Process evaluation log scores
    test_loss = results[0]
    test_accuracy = results[1]
    test_precision = results[2]
    test_recall = results[3]

    # F1-Score from system precision and recall outputs
    if (test_precision + test_recall) > 0:
        test_f1 = 2 * (test_precision * test_recall) / (test_precision + test_recall)
    else:
        test_f1 = 0.0

    # print final report statistics
    print(f"\nFinal Results:")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
    print(f"Test Precision: {test_precision * 100:.2f}%")
    print(f"Test F1-Score: {test_f1 * 100:.2f}%")