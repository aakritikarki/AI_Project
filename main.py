from fastapi import FastAPI, UploadFile, File,Request
from fastapi.responses import JSONResponse,HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import tensorflow as tf
from PIL import Image
import numpy as np
import io

app = FastAPI()

#load the trained MLP model
model= tf.keras.models.load_model('mlp_model.keras')
class_names=['Flower', 'Bird', 'Human', 'Elephant', 'Car']
image_size=(64,64)

templetes=Jinja2Templates(directory="templates")

@app.get("/",response_class=HTMLResponse)
async def home(Request: Request):
    print("Serving index.html")
    return templetes.TemplateResponse("index.html",{"request":Request})

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read the uploaded file
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image = image.resize(image_size)
        image_array = np.array(image,dtype=np.float32)  # Normalize the image
        image_array = np.expand_dims(image_array, axis=0)  # Add batch dimension

        # Make prediction
        predictions = model.predict(image_array)
        predicted_class = class_names[np.argmax(predictions[0])]
        confidence = np.max(predictions[0])

        return JSONResponse(content={"predicted_class": predicted_class, "confidence": float(confidence)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)

    #this is aakriti