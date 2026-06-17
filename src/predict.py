import tensorflow as tf
import numpy as np
model=tf.keras.models.load_model("../model/digit_model.keras")
mnist=tf.keras.datasets.mnist
(X_train,y_train),(X_test,y_test)=mnist.load_data()
X_test=X_test/255.0


X_test=X_test.reshape(-1,28,28,1)
image=X_test[5:6]

prediction=model.predict(image)
digit=np.argmax(prediction)

print(f"model prediction:{digit}")
print(f"Actual answer:{y_test[5]}")