from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np

app=Flask(__name__)

model=tf.keras.models.load_model("model/digit_model.keras")
@app.route("/predict",methods=["POST"])
def predict():
    #user ka bheja hua json data
    data=request.json
    #image extraxt kro
    image=np.array(data["image"])

    image=image.reshape(-1,28,28,1)

    prediction=model.predict(image)
    digit=np.argmax(prediction)

    return jsonify({"digit": int(digit)})

if __name__ == "__main__":
    app.run(debug=True)

