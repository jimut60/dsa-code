import tensorflow as tf
y_true = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
y_pred = [[1.1, 2.2, 3.3], [4.4, 5.5, 6.6]]

mae = tf.keras.losses.MeanAbsoluteError()
loss = mae(y_true, y_pred)
print("MAE Loss:", loss.numpy())
