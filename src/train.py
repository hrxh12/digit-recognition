#tensor flow deep learning library
import tensorflow as tf

#matplotlib for graphs
import matplotlib as mlt

#data load karna 
#MNIST 7000 handwritten digits hai
mnist=tf.keras.datasets.mnist
#load karo already train/test split hai
#X= digit images , y= actual number 0-9
(X_train,y_train), (X_test, y_test)=mnist.load_data()

#now preprocessing Normalize pixels 0-255 ko 0-1 banao 
#chhote no = better learning
X_train=X_train/255.0
X_test=X_test/255.0


#Reshape: CNN ko 4D chahiye (images,height,width,channels)
#channels=1 kyuki Grayscale (black-white)
#-1=python khud images count kar le
X_train=X_train.reshape(-1,28,28,1)
X_train=X_train.reshape(-1,28,28,1)

print(f"After Reshaping:{X_train.shape}")
print("preprocessing done!")

#now CNN model
#Sequential layers ek k baad ek
model=tf.keras.models.Sequential([
    #conv2D 32 filters patterns dhundenge(edges, lines)
    #(3,3)=3x3 windows jo image pe ghoomega
    #relu=negative ko zero krta
    #input_shape pehli layer ko data shape batao
    tf.keras.layers.Conv2D(32, (3,3), activation="relu", input_shape=(28,28,1)),
    
    #MaxPooling image aadha chota karo (2x2 mein max lo)
    tf.keras.layers.MaxPooling2D((2,2)),

    #conv2D 64 filters,bade patterns (curves,shapes)
    tf.keras.layers.Conv2D(64,(3,3), activation="relu"),

    #MaxPooling phir chhota karo
    tf.keras.layers.MaxPooling2D((2,2)),

    #flatten 2D image ko 1D line banao
    tf.keras.layers.Flatten(),

    #Dense 64 neurons sochenge 
    tf.keras.layers.Dense(64, activation="relu"),

    #outputs 10 neurons (digits 0-9)
    #softmax=har digit ki probability
    tf.keras.layers.Dense(10,activation="softmax")
])
model.summary()

#Complie-MODELS ko rule batao
#optimizer=model kaise seekhe (adam=bext generall choice)
#loss=galti kaise measure kare
#metircs kya track kre (accuracy)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

#now training
#epochs=5 poora data 5 baar padho
#har baar model thoda aur acha hota hai
print("Training modle")
model.fit(X_train,y_train, epochs=5)

#TEST
test_loss, test_acc=model.evaluate(X_test,y_test)
print(f"\nTest Accuracy: {test_acc*100:2f}%")

#SAVING MODEL
model.save("../model/digit_model.keras")
print("Model Saved") 