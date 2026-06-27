# import numpy as np
# import uvicorn
# from fastapi import FastAPI, File, UploadFile
# from PIL import Image
# from io import BytesIO
# import tensorflow as tf
# from fastapi.middleware.cors import CORSMiddleware
#
#
#
# app = FastAPI()
#
# origins = [
#    "http://localhost:3000/"
# ]
#
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
#
# MODEL = tf.keras.models.load_model("../CNN Models/1")
# CLASS_NAMES = ["Malignant","Benign","Normal"]
#
# @app.get("/ping")
# async def ping():
#     return "Hello, I am alive"
#
# def read_as_image(data) -> np.ndarray:
#     image = np.array(Image.open(BytesIO(data)))
#     return image
# @app.post("/predict")
# async def predict(
#         file: UploadFile = File(...)
# ):
#         image = read_as_image(await file.read())
#
#         img_batch = np.expand_dims(image,0)
#
#         predictions = MODEL.predict(img_batch)
#         predicted_class= CLASS_NAMES[np.argmax(predictions[0])]
#         confidence = np.max(predictions[0])
#         return {
#             'class' : predicted_class,
#             'confidence' :float(confidence)
#         }
#
#
#
# if __name__ == "__main__":
#     uvicorn.run(app, host='0.0.0.0', port=7000)
#
# import numpy as np
# import uvicorn
# from fastapi import FastAPI, File, UploadFile, HTTPException
# from PIL import Image
# from io import BytesIO
# import tensorflow as tf
# from fastapi.middleware.cors import CORSMiddleware
#
# app = FastAPI()
#
# origins = [
#    "http://localhost:3000"
# ]
#
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=origins,
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )
#
# MODEL = tf.keras.models.load_model("../CNN Models/1")
# CLASS_NAMES = ["Malignant", "Benign", "Normal"]
#
# @app.get("/ping")
# async def ping():
#     return "Hello, I am alive"
#
# def read_as_image(data) -> np.ndarray:
#     image = np.array(Image.open(BytesIO(data)))
#     return image
#
# @app.post("/predict")
# async def predict(file: UploadFile = File(...)):
#     try:
#         image = read_as_image(await file.read())
#
#         img_batch = np.expand_dims(image, 0)
#
#         predictions = MODEL.predict(img_batch)
#         predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
#         confidence = float(np.max(predictions[0]))
#
#         return {
#             'class': predicted_class,
#             'confidence': confidence
#         }
#     except Exception as e:
#         # Log the error for debugging purposes
#         print(f"Error during prediction: {e}")
#         # Raise a more specific HTTPException with a 500 status code
#         raise HTTPException(status_code=500, detail="Internal Server Error")
#
# if __name__ == "__main__":
#     uvicorn.run(app, host='0.0.0.0', port=7000)


import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image
from io import BytesIO
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

origins = [
   "http://localhost:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL = tf.keras.models.load_model("../CNN Models/1")
CLASS_NAMES = ["Malignant", "Benign", "Normal"]

@app.get("/ping")
async def ping():
    return "Hello, I am alive"

def read_as_image(data) -> np.ndarray:
    image = Image.open(BytesIO(data))
    # Resize the image to (512, 512)
    image = image.resize((512, 512))
    return np.array(image)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image = read_as_image(await file.read())

        img_batch = np.expand_dims(image, 0)

        predictions = MODEL.predict(img_batch)
        predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
        confidence = float(np.max(predictions[0]))

        return {
            'class': predicted_class,
            'confidence': confidence
        }
    except Exception as e:
        # Log the error for debugging purposes
        print(f"Error during prediction: {e}")
        # Raise a more specific HTTPException with a 500 status code
        raise HTTPException(status_code=500, detail="Internal Server Error")

if __name__ == "__main__":
    uvicorn.run(app, host='0.0.0.0', port=7000)