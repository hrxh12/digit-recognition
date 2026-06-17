import tensorflow as tf
import json
mnist=tf.keras.datasets.mnist
(_ , _),(X_test, y_test)=mnist.load_data()
# X_test[0] = pehli test image
# yeh ek 28x28 ka numpy array hai (784 numbers)
# .tolist() = numpy array ko normal Python list banao
# KYUN? JSON numpy array nahi samajhta
#       JSON sirf list samajhta hai
#       isliye convert karna zaruri hai
image=X_test[0].tolist()

with open("test_image.json", "w") as f:
    # image ko JSON format mein file mein likho
    # format banega: {"image": [[...784 numbers...]]}
    #
    # KYUN yeh format? Kyunki app.py mein humne likha tha:
    # data["image"]  ← API "image" key dhundhti hai
    # isliye same format banana padega
    json.dump({"image": image}, f)


# print karo ki file ban gayi + actual answer kya hai
# y_test[0] = pehli image ka sahi answer
# isse Postman ka result compare kar sakte ho
# "API ne 7 bola? actual bhi 7 tha? sahi!"  
print("Saved! Actual digit:", y_test[0])