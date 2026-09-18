Digit Recognition Project
========================

This project trains and uses a TensorFlow/Keras model to recognize handwritten digits from the MNIST dataset.

Project structure
-----------------
- app.py              - Flask API that serves predictions
- src/train.py        - model training script
- src/predict.py      - quick model check on a sample image
- src/get_image.py    - saves a sample image as JSON for API testing
- src/test_image.json - sample image payload in JSON format
- model/digit_model.keras - trained model file
- requirements.txt    - Python dependencies
- comments.txt        - notes and comments in the original training code

Requirements
------------
Install the required packages:

pip install tensorflow flask numpy

Optional:
- matplotlib

Run the API
-----------
From the project root:

python app.py

The app runs a Flask server and exposes:

POST /predict

Request body format:
{
  "image": [
    [0, 0, 0, 0, ...],
    ...
  ]
}

Important:
- The image must be a 28x28 grayscale array.
- The API reshapes it to (1, 28, 28, 1) before prediction.
- The response returns the predicted digit:

{
  "digit": 7
}

Training the model
------------------
To retrain the model:

python src/train.py

This script:
- loads the MNIST dataset
- normalizes pixel values to 0-1
- reshapes the data for CNN input
- builds a CNN model
- trains for 5 epochs
- saves the model to model/digit_model.keras

Quick prediction check
----------------------
To test the saved model on a sample image:

python src/predict.py

This loads the trained model and predicts a digit from the MNIST test set.

Creating test image JSON
------------------------
To generate a JSON sample used by the API:

python src/get_image.py

This writes the first test image into src/test_image.json.

Notes
-----
- The model file is in Keras format (.keras).
- TensorFlow is required to load and run the model.
- The app expects JSON input from a client such as Postman, curl, or a frontend app.

Example with curl:
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d @src/test_image.json

If the image is valid, the server will return the predicted digit.
